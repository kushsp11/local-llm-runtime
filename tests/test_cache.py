from llmrt.memory.cache import ByteLRUCache


def test_lru_eviction():
    c = ByteLRUCache(10)
    c.put("a", b"12345")
    c.put("b", b"67890")
    assert c.get("a") == b"12345"
    c.put("c", b"xyz")
    assert c.get("b") is None
    assert c.get("a") == b"12345"
    assert c.get("c") == b"xyz"
