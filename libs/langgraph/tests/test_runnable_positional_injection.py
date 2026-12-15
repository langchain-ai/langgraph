from typing import Any
from langgraph._internal._runnable import RunnableCallable


def test_explode_args_does_not_reinject_positional_config_or_store() -> None:
    def helper(x: int, config: Any, store: Any = None) -> tuple[int, Any, Any]:
        return (x, config, store)

    rc = RunnableCallable(helper, explode_args=True)
    custom_cfg = {"tags": ["custom"]}
    custom_store = object()
    res = rc.invoke(((42, custom_cfg, custom_store), {}), config={"tags": ["injected"]})
    assert res == (42, custom_cfg, custom_store)
