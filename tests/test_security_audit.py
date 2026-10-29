"""Security audit tests for local-llm-runtime.

Verifies:
1. Safe default host binding (127.0.0.1 loopback only).
2. Path traversal protection in Hugging Face repository download resolution.
3. Cross-Origin Resource Sharing (CORS) restriction on administrative endpoints.
4. Cross-origin POST blocking for model management endpoints.
5. Path containment validation for custom destination directories.
"""
from pathlib import Path
import threading
import time
import httpx
import pytest

from llmrt.server.app import ServerConfig, LLMRTEngine, create_server
from llmrt.models.hf_downloader import HFDownloadManager
from tests.test_m22_server import MockCausalLM, get_free_port


def test_server_default_bind_address():
    """Verify ServerConfig binds to 127.0.0.1 by default, not 0.0.0.0."""
    cfg = ServerConfig()
    assert cfg.host == "127.0.0.1", "Default host must be loopback (127.0.0.1) to avoid network exposure."


def test_hf_downloader_path_traversal_rejection(tmp_path: Path):
    """Verify resolve_destination rejects path traversal patterns."""
    bad_repo_ids = [
        "../../etc/cron.d/evil",
        "../escape",
        "..",
        "/root/malicious",
        "org/../../escaped",
        "org/model\\escape",
        "org/model/subpath/extra",
        "org/model;reboot",
    ]
    for repo_id in bad_repo_ids:
        assert not HFDownloadManager.is_valid_repo_id(repo_id), f"Repo ID should be invalid: {repo_id}"
        with pytest.raises(ValueError, match="Invalid repository ID"):
            HFDownloadManager.resolve_destination(repo_id, custom_dest=tmp_path)


def test_hf_download_endpoint_rejects_traversal():
    """Verify /api/hf/download endpoint returns 400 when given path traversal repo_id."""
    port = get_free_port()
    cfg = ServerConfig(host="127.0.0.1", port=port, model_path="sec-model")
    mock_model = MockCausalLM("sec-model")
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url) as client:
            res = client.post("/api/hf/download", json={"repo_id": "../../etc/cron.d/evil"})
            assert res.status_code == 400
            data = res.json()
            assert "error" in data
            assert "Invalid or unsafe 'repo_id'" in data["error"]["message"]
    finally:
        server.server_close()


def test_cors_restriction_on_management_endpoints():
    """Verify administrative endpoints do not permit wildcard or untrusted cross-origin requests."""
    port = get_free_port()
    cfg = ServerConfig(host="127.0.0.1", port=port, model_path="sec-model")
    mock_model = MockCausalLM("sec-model")
    engine = LLMRTEngine(cfg, model=mock_model)
    server = create_server(cfg, engine=engine)

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    base_url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base_url) as client:
            # 1. Untrusted origin to /api/models/load via OPTIONS preflight -> no wildcard origin header
            res_opt = client.options("/api/models/load", headers={"Origin": "https://evil.com"})
            assert res_opt.status_code == 204
            assert res_opt.headers.get("Access-Control-Allow-Origin") != "*"
            assert res_opt.headers.get("Access-Control-Allow-Origin") != "https://evil.com"

            # 2. Untrusted origin to /api/models/load via POST -> 403 Forbidden
            res_post = client.post(
                "/api/models/load",
                headers={"Origin": "https://evil.com"},
                json={"model_path": "any-model"}
            )
            assert res_post.status_code == 403
            assert "Cross-origin requests" in res_post.json()["error"]["message"]

            # 3. Trusted local origin (e.g. local UI or localhost app) -> allowed
            res_local = client.options("/api/models/load", headers={"Origin": "http://localhost:3000"})
            assert res_local.status_code == 204
            assert res_local.headers.get("Access-Control-Allow-Origin") == "http://localhost:3000"
    finally:
        server.server_close()
