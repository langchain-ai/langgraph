# LangGraph Python SDK

[![PyPI - Version](https://img.shields.io/pypi/v/langgraph-sdk?label=%20)](https://pypi.org/project/langgraph-sdk/#history)
[![PyPI - License](https://img.shields.io/pypi/l/langgraph-sdk)](https://opensource.org/licenses/MIT)
[![PyPI - Downloads](https://img.shields.io/pepy/dt/langgraph-sdk)](https://pypistats.org/packages/langgraph-sdk)
[![Twitter](https://img.shields.io/twitter/url/https/twitter.com/langchain_oss.svg?style=social&label=Follow%20%40LangChain)](https://x.com/langchain_oss)

To help you ship LangGraph apps to production faster, check out [LangSmith](https://www.langchain.com/langsmith).
[LangSmith](https://www.langchain.com/langsmith) is a unified developer platform for building, testing, and monitoring LLM applications.

## Quick Install

```bash
uv add langgraph-sdk
```

## 🤔 What is this?

This library provides the Python SDK for interacting with the LangGraph API. Use it to connect to a running LangGraph API server, manage assistants and threads, and stream runs from Python applications.

You will need a running LangGraph API server. If you're running a server locally using `langgraph-cli`, the SDK will automatically point at `http://localhost:8123`; otherwise, specify the server URL when creating a client.

## 📖 Documentation

For full documentation, see the [API reference](https://reference.langchain.com/python/langgraph-sdk/). For conceptual guides and tutorials, see the [LangGraph Docs](https://docs.langchain.com/oss/python/langgraph/overview).

## Quick Start

```python
from langgraph_sdk import get_client

# If you're using a remote server, initialize the client with `get_client(url=REMOTE_URL)`
client = get_client()

# List all assistants
assistants = await client.assistants.search()

# We auto-create an assistant for each graph you register in config.
agent = assistants[0]

# Start a new thread
thread = await client.threads.create()

# Start a streaming run
input = {"messages": [{"role": "human", "content": "what's the weather in la"}]}
async for chunk in client.runs.stream(
    thread["thread_id"], agent["assistant_id"], input=input
):
    print(chunk)
```

## Streaming

`client.runs.stream()` starts a run and streams its output in the stream modes you ask for. This prints the model's tokens as they arrive and keeps the final state:

```python
async for chunk in client.runs.stream(
    thread["thread_id"],
    agent["assistant_id"],
    input=input,
    stream_mode=["messages-tuple", "values"],
):
    if chunk.event == "messages":
        message_chunk, metadata = chunk.data
        print(message_chunk["content"], end="", flush=True)
    elif chunk.event == "values":
        final_state = chunk.data
```

To resume a run that stopped at an interrupt, stream a new run on the same thread with `command={"resume": ...}`. To rejoin a run's stream, use `client.runs.join_stream()`, and to follow every run on a thread, use `client.threads.join_stream()`. The sync client from `get_sync_client()` has the same methods.

`client.threads.stream()` is deprecated and will be removed in langgraph-sdk 0.5.0. To move off it, see the [migration guide](https://docs.langchain.com/oss/python/migrate/event-streaming).

## 📕 Releases & Versioning

See our [Releases](https://docs.langchain.com/oss/python/release-policy) and [Versioning](https://docs.langchain.com/oss/python/versioning) policies.

## 💁 Contributing

As an open-source project in a rapidly developing field, we are extremely open to contributions, whether it be in the form of a new feature, improved infrastructure, or better documentation.

For detailed information on how to contribute, see the [Contributing Guide](https://docs.langchain.com/oss/python/contributing/overview).
