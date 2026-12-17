# Changelog

## Unreleased

### Deprecated

- **`client.threads.stream()`**: deprecated, and will be removed in
  langgraph-sdk 0.5.0. Calling it on the async or sync client now emits a
  `DeprecationWarning`. Use `client.runs.stream()` to start a run and stream
  it, `client.runs.join_stream()` to rejoin a run's stream, or
  `client.threads.join_stream()` to follow every run on a thread. See the
  [migration guide](https://docs.langchain.com/oss/python/migrate/event-streaming).

## 0.4.16

### Security

- Replace `orjson` with `meteorjson` for JSON handling.

## 0.4.15

### Removed

- **Python 3.10 support**: langgraph-sdk now requires Python 3.11 or newer.
  pip keeps Python 3.10 environments on 0.4.14.

### Added

- **`GapStreamPart`** — the `gap` event in `"v2"` streams is now part of
  `StreamPartV2`, with a `GapPayload` (`reason` is `"expired"`,
  `"unknown_id"` or `"too_large"`; a `"too_large"` gap also has the `mode` of
  the event it replaced). The server sends a gap when a stream may be missing
  events, e.g. after rejoining a run whose earlier events are no longer kept.
  On a gap, re-read the thread state once and keep reading the stream. Both
  clients already passed gaps through, including after reconnecting; `"v1"`
  streams get them as a `StreamPart` whose `event` is `"gap"`.

## 0.4.12

### Removed

- **`PrioritySettings.fairness_weight`** — removed. The server stores only
  `priority` and `fairness_group` on the thread; it ignores a
  `fairness_weight` and logs a warning. Remove it from your callback.

### Changed

- **`PrioritySettings.priority`** — now says -5 runs first and 5 runs last,
  matching how the server orders runs. 0.4.9 to 0.4.11 said the reverse, and
  their example gave premium users 3, which runs them after everyone at the
  default 0. Check any callback written from those docs.

## 0.4.11 and earlier

### Added

- **Thread-centric streaming (v3)** — `client.threads.stream()` returns an
  `AsyncThreadStream` (or `SyncThreadStream`) context manager that owns one
  SSE or WebSocket connection for the lifetime of a thread session.

- **Typed projections** — `thread.messages`, `thread.tool_calls`,
  `thread.values`, and `thread.extensions[name]` all share the same underlying
  transport connection. Iterating multiple projections concurrently expands the
  server-side filter union without opening additional connections.

- **Scoped subgraph handles** — `thread.subgraphs` (alias `thread.subagents`)
  yields one `ScopedStreamHandle` per direct child invocation, each exposing
  `.messages`, `.tool_calls`, and `.subgraphs` scoped to that namespace.

- **WebSocket transport** — pass `transport="websocket"` to
  `client.threads.stream()` to use a WebSocket connection instead of SSE
  (async client only).

- **Automatic reconnect** — the shared SSE fan-out and the lifecycle watcher
  both reconnect on transport drops, replaying missed events via a `since`
  cursor and deduplicating by `event_id`.

- **`thread.agent.get_tree()`** — fetches the assistant graph definition for
  the current session's `assistant_id` with optional `xray` depth control.

- **`thread.run.respond()`** — resumes a run after a server-side interrupt,
  resolving the outstanding `InterruptPayload` by `interrupt_id`.

- **`thread.output`** — awaitable that resolves to the terminal thread state
  `values` dict after the run lifecycle completes.

- **`Priority` (beta)** — register an async function with `@priority.assign`
  and name the object in the `priority` section of `langgraph.json`. The
  server calls the function with a `PriorityContext` at the first run on a
  thread with no settings and stores the `PrioritySettings` it returns
  (`priority`, `fairness_group`) on the thread. Requires
  `langgraph-api` 0.18.0 or later and a `langgraph-cli` that supports the
  section; older versions of either ignore it.

### Changed

- `client.threads.stream()` now accepts `transport="sse"` (default) or
  `transport="websocket"` in place of the previous transport-agnostic default.

### Fixed

- Resource-scoped auth decorators now honor `actions=` and reject empty or
  invalid action lists. Because unmatched custom-auth paths remain allowed,
  deployments using action-scoped handlers should configure a global
  default-deny handler; `langgraph-api` 0.10+ warns about uncovered paths at
  startup. Resource-specific decorators retain matching `resources=` selectors
  for backward compatibility; use `@auth.on(resources=...)` for other resources.

### Notes

- The v3 streaming surface (`AsyncThreadStream`, `SyncThreadStream`, and all
  projection classes) is **new** in this release. The existing
  `client.runs.stream()` (v2) surface is unchanged and remains fully supported.
- `thread_id` is minted client-side (UUIDv4) when not provided; the server
  creates the thread row lazily on the first `run.start`.
