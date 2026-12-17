# Migration Guide: `client.threads.stream()` to `client.runs.stream()`

`client.threads.stream()`, the thread-centric (v3) streaming session, is
deprecated and will be removed in langgraph-sdk 0.5.0. Move to
`client.runs.stream()`, which starts a run and streams it in the stream modes
you ask for. To rejoin a run's stream, use `client.runs.join_stream()`, and to
follow every run on a thread, use `client.threads.join_stream()`. For the full
guide, see
[Move from event streaming to stream()](https://docs.langchain.com/oss/python/migrate/event-streaming).

## Minimal before/after

**Before: `client.threads.stream()`**

```python
from langgraph_sdk import get_client

client = get_client()

async with client.threads.stream(assistant_id="agent") as thread:
    await thread.run.start(input={"messages": [{"role": "user", "content": "hello"}]})

    async for stream in thread.messages:
        print(await stream.text)

    final_state = await thread.output
```

**After: `client.runs.stream()`**

```python
from langgraph_sdk import get_client

client = get_client()

thread = await client.threads.create()
async for chunk in client.runs.stream(
    thread["thread_id"],
    "agent",
    input={"messages": [{"role": "user", "content": "hello"}]},
    stream_mode=["messages-tuple", "values"],
):
    if chunk.event == "messages":
        message_chunk, metadata = chunk.data
        print(message_chunk["content"], end="", flush=True)
    elif chunk.event == "values":
        final_state = chunk.data
```

## What replaces what

| `client.threads.stream()` | Replacement |
|---|---|
| A thread ID minted client-side | `client.threads.create()`, or `if_not_exists="create"` on `client.runs.stream()` |
| `thread.run.start(input=...)` | `client.runs.stream(thread_id, assistant_id, input=...)` |
| `thread.messages` | `stream_mode="messages-tuple"`, events named `messages` |
| `thread.values`, `thread.output` | `stream_mode="values"`, the last `values` event |
| `thread.tool_calls` | `stream_mode="tools"` |
| `thread.extensions[name]` | `stream_mode="custom"`, written in the graph with `get_stream_writer()` |
| `thread.subgraphs`, `thread.subagents` | `stream_subgraphs=True`. A subgraph's events carry its namespace after a `\|` in the event name |
| `thread.interrupted`, `thread.interrupts` | An `__interrupt__` key in a `values` event |
| `thread.run.respond(...)` | `client.runs.stream(thread_id, assistant_id, command={"resume": ...})` |
| `client.threads.stream(thread_id=...)` to reattach | `client.runs.join_stream(thread_id, run_id)`, or `client.threads.join_stream(thread_id)` |
| `thread.agent.get_tree()` | `client.assistants.get_graph(assistant_id)` |
| `transport="websocket"` | None. `client.runs.stream()` streams over HTTP with SSE |

## Interrupts

A run ends when the graph stops at an interrupt. In place of
`thread.run.respond()`, start a new run on the same thread with
`command={"resume": ...}`:

```python
interrupts = []
async for chunk in client.runs.stream(
    thread["thread_id"],
    "agent",
    input={"messages": [{"role": "user", "content": "book a flight"}]},
    stream_mode="values",
):
    if chunk.event == "values" and "__interrupt__" in chunk.data:
        interrupts = chunk.data["__interrupt__"]

if interrupts:
    async for chunk in client.runs.stream(
        thread["thread_id"],
        "agent",
        command={"resume": "yes, confirm booking"},
        stream_mode="values",
    ):
        if chunk.event == "values":
            final_state = chunk.data
```

## Sync client

The sync client from `get_sync_client()` has the same methods, called without
`async` and `await`.
