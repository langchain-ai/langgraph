import pytest
from langgraph_cli.host_backend import _quote_path_param


def test_quote_path_param_blocks_traversal_and_query_injection() -> None:
    assert _quote_path_param("11111111-1111-1111-1111-111111111111") == "11111111-1111-1111-1111-111111111111"
    assert _quote_path_param("../listeners/target-id") == "..%2Flisteners%2Ftarget-id"
    assert _quote_path_param("dep1/../../v1/other?foo=bar") == "dep1%2F..%2F..%2Fv1%2Fother%3Ffoo%3Dbar"
    assert _quote_path_param("..") == "%2E%2E"
    with pytest.raises(ValueError):
        _quote_path_param("   ")
    with pytest.raises(ValueError):
        _quote_path_param("abc\ndef")
    with pytest.raises(TypeError):
        _quote_path_param(None)  # type: ignore[arg-type]
