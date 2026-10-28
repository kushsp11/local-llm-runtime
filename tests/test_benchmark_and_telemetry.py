import pytest
import httpx
from pathlib import Path
from llmrt.server.app import ServerConfig, create_server


@pytest.fixture
def test_server():
    model_dir = Path("models/SmolLM2-135M")
    if not model_dir.exists():
        pytest.skip("models/SmolLM2-135M required for server tests")

    import socket
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()

    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path=str(model_dir),
        lazy_load=False,
    )
    server = create_server(cfg)
    import threading
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()


def test_api_telemetry_endpoint(test_server):
    with httpx.Client(base_url=test_server, timeout=10.0) as client:
        res = client.get("/api/telemetry")
        assert res.status_code == 200
        data = res.json()
        assert "is_loaded" in data
        assert "active_ram_gb" in data
        assert "system_ram_gb" in data
        assert "kv_cache" in data
        assert "budget_mb" in data["kv_cache"]
        assert "resident_mb" in data["kv_cache"]


def test_api_benchmark_endpoint(test_server):
    with httpx.Client(base_url=test_server, timeout=20.0) as client:
        res = client.post("/api/benchmark/run", json={
            "prompt": "Hello world test",
            "max_tokens": 10,
            "warmup": False,
        })
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert "ttft_ms" in data
        assert "prefill_tok_s" in data
        assert "decode_tok_s" in data
        assert "active_memory_gb" in data
        assert data["completion_tokens"] > 0
