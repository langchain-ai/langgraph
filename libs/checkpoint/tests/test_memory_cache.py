import asyncio

from langgraph.cache.memory import InMemoryCache


def test_in_memory_cache_prunes_empty_namespaces_on_expiry() -> None:
    cache: InMemoryCache[str] = InMemoryCache()
    keys = [((str(i),), "key") for i in range(100)]
    cache.set({key: ("value", 0) for key in keys})

    assert cache.get(keys) == {}
    assert cache._cache == {}


def test_in_memory_cache_keeps_namespace_with_unexpired_keys() -> None:
    cache: InMemoryCache[str] = InMemoryCache()
    ns = ("shared",)
    cache.set(
        {
            (ns, "expired"): ("old", 0),
            (ns, "active"): ("fresh", 60),
        }
    )

    assert cache.get([(ns, "expired")]) == {}
    assert ns in cache._cache
    assert "expired" not in cache._cache[ns]
    assert cache.get([(ns, "active")]) == {(ns, "active"): "fresh"}


def test_in_memory_cache_prunes_empty_namespaces_on_aget() -> None:
    cache: InMemoryCache[str] = InMemoryCache()
    key = (("async_ns",), "key")
    cache.set({key: ("value", 0)})

    assert asyncio.run(cache.aget([key])) == {}
    assert cache._cache == {}
