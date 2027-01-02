import ast
import inspect

import pytest

from langgraph_sdk import Auth


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"actions": "read"}, {"resources": None}],
)
def test_global_handler_factory_accepts_optional_resources(kwargs) -> None:
    auth = Auth()
    tree = ast.parse(inspect.getsource(type(auth.on)))
    cls = tree.body[0]
    assert isinstance(cls, ast.ClassDef)
    factory_overload = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "__call__"
        and node.decorator_list
        and any(arg.arg == "resources" for arg in node.args.kwonlyargs)
    )
    resources = next(
        arg for arg in factory_overload.args.kwonlyargs if arg.arg == "resources"
    )
    assert resources.annotation is not None
    assert ast.unparse(resources.annotation) == "str | Sequence[str] | None"
    default = factory_overload.args.kw_defaults[0]
    assert isinstance(default, ast.Constant) and default.value is None

    @auth.on(**kwargs)
    async def handler(ctx, value):
        del ctx, value
        return None

    if kwargs.get("actions"):
        assert auth._handlers == {("*", "read"): [handler]}
        assert auth._global_handlers == []
    else:
        assert auth._global_handlers == [handler]
        assert auth._handlers == {}


def test_handler_multiple_resources_and_actions() -> None:
    auth = Auth()

    @auth.on(resources=["threads", "assistants"], actions=["read", "search"])
    async def allow_reads(ctx, value):
        del value
        return {"owner": ctx.user.identity}

    assert auth._handlers == {
        ("threads", "read"): [allow_reads],
        ("threads", "search"): [allow_reads],
        ("assistants", "read"): [allow_reads],
        ("assistants", "search"): [allow_reads],
    }


def test_resource_handler_actions_are_scoped() -> None:
    auth = Auth()

    @auth.on
    async def deny_all(ctx, value):
        del ctx, value
        return False

    @auth.on.threads(actions=["create", "search"])
    async def handler(ctx, value):
        del ctx, value
        return None

    @auth.on.threads(actions="create_run")
    async def run_handler(ctx, value):
        del ctx, value
        return None

    assert auth._handlers == {
        ("threads", "create"): [handler],
        ("threads", "search"): [handler],
        ("threads", "create_run"): [run_handler],
    }
    assert auth._global_handlers == [deny_all]


def test_resource_handler_preserves_wildcard() -> None:
    auth = Auth()

    @auth.on.threads
    async def handler(ctx, value):
        del ctx, value
        return None

    assert auth._handlers == {("threads", "*"): [handler]}


def test_resource_handler_preserves_wildcard_with_parentheses() -> None:
    auth = Auth()

    @auth.on.threads()
    async def handler(ctx, value):
        del ctx, value
        return None

    assert auth._handlers == {("threads", "*"): [handler]}


def test_resource_handler_accepts_matching_resource() -> None:
    auth = Auth()

    @auth.on.threads(resources=["threads"], actions="read")
    async def handler(ctx, value):
        del ctx, value
        return None

    assert auth._handlers == {("threads", "read"): [handler]}


@pytest.mark.parametrize(
    "resources", [["assistants"], ["threads", "assistants"], [], [1]]
)
def test_resource_handler_rejects_nonmatching_resources(resources) -> None:
    auth = Auth()

    async def handler(ctx, value):
        del ctx, value
        return None

    with pytest.raises(ValueError, match=r"Use @auth\.on"):
        auth.on.threads(resources=resources)(handler)
    assert auth._handlers == {}


@pytest.mark.parametrize(
    ("resource", "actions", "error"),
    [
        ("threads", [], ValueError),
        ("threads", ["reed"], ValueError),
        ("threads", ["create", "create"], ValueError),
        ("threads", {"create": True}, TypeError),
        ("crons", ["create_run"], ValueError),
    ],
)
def test_resource_handler_rejects_invalid_actions(resource, actions, error) -> None:
    auth = Auth()

    async def handler(ctx, value):
        del ctx, value
        return None

    with pytest.raises(error):
        getattr(auth.on, resource)(actions=actions)(handler)
    assert auth._handlers == {}


def test_resource_handler_registration_is_atomic() -> None:
    auth = Auth()

    @auth.on.threads.read
    async def read_handler(ctx, value):
        del ctx, value
        return None

    async def handler(ctx, value):
        del ctx, value
        return None

    with pytest.raises(ValueError, match="already set"):
        auth.on.threads(actions=["create", "read"])(handler)
    assert auth._handlers == {("threads", "read"): [read_handler]}


@pytest.mark.parametrize(
    ("resources", "actions", "error"),
    [
        (["thread"], ["read"], ValueError),
        (["threads"], ["reed"], ValueError),
        (["crons"], ["create_run"], ValueError),
        ([], ["read"], ValueError),
        (["threads"], [], ValueError),
        (["threads", "threads"], ["read"], ValueError),
        (["threads"], ["read", "read"], ValueError),
        (None, ["reed"], ValueError),
        ({"threads": True}, ["read"], TypeError),
        (["threads"], {"read": True}, TypeError),
    ],
)
def test_global_on_rejects_invalid_resources_and_actions(
    resources, actions, error
) -> None:
    auth = Auth()

    async def handler(ctx, value):
        del ctx, value
        return None

    with pytest.raises(error):
        auth.on(resources=resources, actions=actions)(handler)
    assert auth._handlers == {}


@pytest.mark.parametrize(
    ("actions", "error"),
    [
        ([], ValueError),
        (["reed"], ValueError),
        (["put", "put"], ValueError),
        ({"put": True}, TypeError),
    ],
)
def test_store_on_rejects_invalid_actions(actions, error) -> None:
    auth = Auth()

    async def handler(ctx, value):
        del ctx, value
        return None

    with pytest.raises(error):
        auth.on.store(actions=actions)(handler)
    assert auth._handlers == {}


def test_global_and_store_registration_is_atomic() -> None:
    auth = Auth()

    @auth.on.threads.read
    async def existing_thread(ctx, value):
        del ctx, value
        return None

    @auth.on.store.get
    async def existing_store(ctx, value):
        del ctx, value
        return None

    async def handler(ctx, value):
        del ctx, value
        return None

    with pytest.raises(ValueError, match="already set"):
        auth.on(resources=["assistants", "threads"], actions=["read"])(handler)
    assert ("assistants", "read") not in auth._handlers

    with pytest.raises(ValueError, match="already set"):
        auth.on.store(actions=["put", "get"])(handler)
    assert ("store", "put") not in auth._handlers
