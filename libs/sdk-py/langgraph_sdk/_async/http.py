"""HTTP client for async operations."""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any, cast

import httpx
from langgraph_sdk import _json as orjson

from langgraph_sdk._shared.utilities import (
    _orjson_default,
    _reconnect_delay,
    _run_check_headers,
    _run_url_from_stream_location,
    _validate_reconnect_location,
)
from langgraph_sdk.errors import (
    InternalServerError,
    RateLimitError,
    _araise_for_status_typed,
)
from langgraph_sdk.schema import QueryParamTypes, StreamPart
from langgraph_sdk.sse import SSEDecoder, aiter_lines_raw


class HttpClient:
    """Handle async requests to the LangGraph API.

    Adds additional error messaging & content handling above the
    provided httpx client.

    Attributes:
        client (httpx.AsyncClient): Underlying HTTPX async client.
    """

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def get(
        self,
        path: str,
        *,
        params: QueryParamTypes | None = None,
        headers: Mapping[str, str] | None = None,
        on_response: Callable[[httpx.Response], None] | None = None,
    ) -> Any:
        """Send a `GET` request."""
        r = await self.client.get(path, params=params, headers=headers)
        if on_response:
            on_response(r)
        await _araise_for_status_typed(r)
        return await _adecode_json(r)

    async def post(
        self,
        path: str,
        *,
        json: dict[str, Any] | list | None,
        params: QueryParamTypes | None = None,
        headers: Mapping[str, str] | None = None,
        on_response: Callable[[httpx.Response], None] | None = None,
    ) -> Any:
        """Send a `POST` request."""
        if json is not None:
            request_headers, content = await _aencode_json(json)
        else:
            request_headers, content = {}, b""
        # Merge headers, with runtime headers taking precedence
        if headers:
            request_headers.update(headers)
        r = await self.client.post(
            path, headers=request_headers, content=content, params=params
        )
        if on_response:
            on_response(r)
        await _araise_for_status_typed(r)
        return await _adecode_json(r)

    async def put(
        self,
        path: str,
        *,
        json: dict,
        params: QueryParamTypes | None = None,
        headers: Mapping[str, str] | None = None,
        on_response: Callable[[httpx.Response], None] | None = None,
    ) -> Any:
        """Send a `PUT` request."""
        request_headers, content = await _aencode_json(json)
        if headers:
            request_headers.update(headers)
        r = await self.client.put(
            path, headers=request_headers, content=content, params=params
        )
        if on_response:
            on_response(r)
        await _araise_for_status_typed(r)
        return await _adecode_json(r)

    async def patch(
        self,
        path: str,
        *,
        json: dict,
        params: QueryParamTypes | None = None,
        headers: Mapping[str, str] | None = None,
        on_response: Callable[[httpx.Response], None] | None = None,
    ) -> Any:
        """Send a `PATCH` request."""
        request_headers, content = await _aencode_json(json)
        if headers:
            request_headers.update(headers)
        r = await self.client.patch(
            path, headers=request_headers, content=content, params=params
        )
        if on_response:
            on_response(r)
        await _araise_for_status_typed(r)
        return await _adecode_json(r)

    async def delete(
        self,
        path: str,
        *,
        json: Any | None = None,
        params: QueryParamTypes | None = None,
        headers: Mapping[str, str] | None = None,
        on_response: Callable[[httpx.Response], None] | None = None,
    ) -> None:
        """Send a `DELETE` request."""
        r = await self.client.request(
            "DELETE", path, json=json, params=params, headers=headers
        )
        if on_response:
            on_response(r)
        await _araise_for_status_typed(r)

    async def request_reconnect(
        self,
        path: str,
        method: str,
        *,
        json: dict[str, Any] | None = None,
        params: QueryParamTypes | None = None,
        headers: Mapping[str, str] | None = None,
        on_response: Callable[[httpx.Response], None] | None = None,
        reconnect_limit: int = 5,
    ) -> Any:
        """Send a request that reconnects to its Location header if the response is
        cut off, with backoff between attempts."""
        request_headers, content = await _aencode_json(json)
        if headers:
            request_headers.update(headers)
        async with self.client.stream(
            method, path, headers=request_headers, content=content, params=params
        ) as r:
            if on_response:
                on_response(r)
            try:
                r.raise_for_status()
            except httpx.HTTPStatusError as e:
                body = (await r.aread()).decode()
                e.add_note(body)
                raise e
            loc = r.headers.get("location")
            if reconnect_limit <= 0 or not loc:
                return await _adecode_json(r)
            _validate_reconnect_location(self.client.base_url, loc)
            try:
                return await _adecode_json(r)
            except httpx.HTTPError:
                warnings.warn(
                    f"Request failed, attempting reconnect to Location: {loc}",
                    stacklevel=2,
                )
                await r.aclose()
                for attempt in range(reconnect_limit):
                    await asyncio.sleep(_reconnect_delay(attempt, base=1.0, cap=5.0))
                    # A restart or a deploy looks like a refused connection, a
                    # dropped body, a 429 or a 5xx; other errors won't go away.
                    try:
                        return await self.request_reconnect(
                            loc,
                            "GET",
                            headers=headers,
                            # don't pass on_response so it's only called once
                            reconnect_limit=0,
                        )
                    except httpx.HTTPStatusError as err:
                        status = err.response.status_code
                        if attempt == reconnect_limit - 1 or (
                            status != 429 and status < 500
                        ):
                            raise
                    except httpx.TransportError:
                        if attempt == reconnect_limit - 1:
                            raise

    async def stream(
        self,
        path: str,
        method: str,
        *,
        json: dict[str, Any] | None = None,
        params: QueryParamTypes | None = None,
        headers: Mapping[str, str] | None = None,
        on_response: Callable[[httpx.Response], None] | None = None,
    ) -> AsyncIterator[StreamPart]:
        """Stream results using SSE."""
        request_headers, content = await _aencode_json(json)
        request_headers["Accept"] = "text/event-stream"
        request_headers["Cache-Control"] = "no-store"
        # Add runtime headers with precedence
        if headers:
            request_headers.update(headers)

        reconnect_headers = {
            key: value
            for key, value in request_headers.items()
            if key.lower() not in {"content-length", "content-type"}
        }

        last_event_id: str | None = None
        reconnect_path: str | None = None
        reconnect_attempts = 0
        max_reconnect_attempts = 5
        run_ended = False

        while True:
            current_headers = dict(
                request_headers if reconnect_path is None else reconnect_headers
            )
            if last_event_id is not None:
                current_headers = {
                    key: value
                    for key, value in current_headers.items()
                    if key.lower() != "last-event-id"
                }
            if last_event_id:
                current_headers["Last-Event-ID"] = last_event_id
            if reconnect_path is not None and not any(
                key.lower() == "last-event-id" and value
                for key, value in current_headers.items()
            ):
                warnings.warn(
                    "Reconnecting without a Last-Event-ID, so events sent while "
                    "disconnected are not replayed. The in-memory server used by "
                    "`langgraph dev` only sends the event IDs a reconnect resumes "
                    "from for runs created with stream_resumable=True.",
                    stacklevel=2,
                )

            current_method = method if reconnect_path is None else "GET"
            current_content = content if reconnect_path is None else None
            current_params = params if reconnect_path is None else None

            reconnect_cause: httpx.HTTPError | None = None
            try:
                async with self.client.stream(
                    current_method,
                    reconnect_path or path,
                    headers=current_headers,
                    content=current_content,
                    params=current_params,
                ) as res:
                    if reconnect_path is None and on_response:
                        on_response(res)
                    # check status
                    await _araise_for_status_typed(res)
                    # check content type
                    content_type = res.headers.get("content-type", "").partition(";")[0]
                    if "text/event-stream" not in content_type:
                        raise httpx.TransportError(
                            "Expected response header Content-Type to contain 'text/event-stream', "
                            f"got {content_type!r}"
                        )

                    reconnect_location = res.headers.get("location")
                    if reconnect_location:
                        _validate_reconnect_location(
                            self.client.base_url, reconnect_location
                        )
                        reconnect_path = reconnect_location

                    # parse SSE
                    decoder = SSEDecoder(last_event_id=last_event_id)
                    try:
                        async for line in aiter_lines_raw(res):
                            sse = decoder.decode(line=cast("bytes", line).rstrip(b"\n"))
                            if sse is not None:
                                if decoder.last_event_id is not None:
                                    last_event_id = decoder.last_event_id
                                if sse.event or decoder.has_data:
                                    # Progress since the last drop earns a fresh
                                    # set of reconnect attempts.
                                    reconnect_attempts = 0
                                    run_ended |= sse.event in ("end", "error")
                                    yield sse
                    except httpx.HTTPError as err:
                        # httpx.TransportError inherits from HTTPError, so transient
                        # disconnects during streaming land here.
                        if reconnect_path is None:
                            raise
                        reconnect_cause = err
                    else:
                        if sse := decoder.decode(b""):
                            if decoder.last_event_id is not None:
                                last_event_id = decoder.last_event_id
                            if sse.event or decoder.has_data:
                                # decoder.decode(b"") flushes the in-flight event and may
                                # return an empty placeholder when there is no pending
                                # message. Skip these no-op events so the stream doesn't
                                # emit a trailing blank item after reconnects.
                                run_ended |= sse.event in ("end", "error")
                                yield sse
            except (httpx.TransportError, RateLimitError, InternalServerError) as err:
                # A reconnect that can't open (connection refused, 429, 5xx or a
                # non-SSE body) usually means the server is restarting or
                # mid-deploy, so retry it like a drop. Before the server sends a
                # Location there is nothing to reconnect to, so raise.
                if reconnect_path is None:
                    raise
                reconnect_cause = err
            # A run's stream closes cleanly both when the run ends and when a
            # proxy timeout or a server restart cuts it. Without an `end` or
            # `error` event the two look the same, so ask the run.
            if reconnect_cause is None and reconnect_path is not None and not run_ended:
                reconnect_cause = await _acheck_run(
                    self.client, reconnect_path, reconnect_headers
                )
            if reconnect_cause is not None:
                reconnect_attempts += 1
                if reconnect_attempts > max_reconnect_attempts:
                    raise httpx.TransportError(
                        "Exceeded maximum SSE reconnection attempts"
                    ) from reconnect_cause
                await asyncio.sleep(
                    _reconnect_delay(reconnect_attempts - 1, base=1.0, cap=5.0)
                )
                continue
            break


async def _aencode_json(json: Any) -> tuple[dict[str, str], bytes | None]:
    if json is None:
        return {}, None
    body = await asyncio.get_running_loop().run_in_executor(
        None,
        orjson.dumps,
        json,
        _orjson_default,
        orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS,
    )
    content_length = str(len(body))
    content_type = "application/json"
    headers = {"Content-Length": content_length, "Content-Type": content_type}
    return headers, body


async def _adecode_json(r: httpx.Response) -> Any:
    body = await r.aread()
    return (
        await asyncio.get_running_loop().run_in_executor(None, orjson.loads, body)
        if body
        else None
    )


async def _acheck_run(
    client: httpx.AsyncClient, stream_location: str, headers: Mapping[str, str]
) -> httpx.HTTPError | None:
    run_url = _run_url_from_stream_location(stream_location)
    if run_url is None:
        return None
    try:
        r = await client.get(run_url, headers=_run_check_headers(headers))
        if r.status_code == 429 or r.status_code >= 500:
            await _araise_for_status_typed(r)
        status = (await _adecode_json(r))["status"] if r.is_success else None
    except (httpx.TransportError, RateLimitError, InternalServerError) as err:
        # The restart that closed the stream can fail the check too, so retry
        # it like a drop.
        return err
    except Exception:
        # Anything else must not turn a normal end of stream into an error.
        return None
    if status in ("pending", "running"):
        return httpx.TransportError(
            "Stream closed while the run was still pending or running"
        )
    return None
