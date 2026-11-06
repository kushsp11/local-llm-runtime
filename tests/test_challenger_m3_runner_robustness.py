"""Empirical Challenger Tests for Milestone 3: Pytest Environment & Test Runner Robustness.

Verifies:
1. Bare pytest execution without PYTHONPATH from repository root.
2. Bare pytest execution from `tests/` subdirectory.
3. Bare pytest execution from `src/` subdirectory.
4. Pytest execution from an external directory (/tmp).
5. Pytest resilience against adversarial/bogus PYTHONPATH values.
6. Execution via `python -m pytest`.
7. Subprocess environment variable isolation (no leaks).
8. Server shutdown and socket/process cleanup.
9. `pyproject.toml` configuration syntax and options validation.
10. Cross-suite execution order invariance (no state leakage between suites).
"""
from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
import tomllib
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTEST_BIN = REPO_ROOT / ".venv" / "bin" / "pytest"
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"


def _clean_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a minimal clean environment without PYTHONPATH."""
    env = {
        "HOME": os.environ.get("HOME", "/tmp"),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
    }
    if "USER" in os.environ:
        env["USER"] = os.environ["USER"]
    if extra_env:
        env.update(extra_env)
    return env


def test_pyproject_toml_configuration():
    """Verify pyproject.toml has correct pytest configuration."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.exists(), "pyproject.toml missing"
    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)

    pytest_conf = data.get("tool", {}).get("pytest", {}).get("ini_options", {})
    assert "src" in pytest_conf.get("pythonpath", []), "pythonpath must contain 'src'"
    assert "tests" in pytest_conf.get("testpaths", []), "testpaths must contain 'tests'"


def test_bare_pytest_from_root_clean_env():
    """Verify pytest runs from REPO_ROOT with clean environment and no PYTHONPATH."""
    res = subprocess.run(
        [str(PYTEST_BIN), "tests/test_kv_cache.py", "-q"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"Bare pytest failed: {res.stderr}\n{res.stdout}"
    assert "passed" in res.stdout


def test_bare_pytest_from_tests_directory():
    """Verify pytest runs when invoked inside the tests/ subdirectory."""
    res = subprocess.run(
        [str(PYTEST_BIN), "test_kv_cache.py", "-q"],
        cwd=str(REPO_ROOT / "tests"),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"Pytest in tests/ failed: {res.stderr}\n{res.stdout}"
    assert "passed" in res.stdout


def test_bare_pytest_from_src_directory():
    """Verify pytest runs when invoked inside the src/ subdirectory."""
    res = subprocess.run(
        [str(PYTEST_BIN), str(REPO_ROOT / "tests" / "test_kv_cache.py"), "-q"],
        cwd=str(REPO_ROOT / "src"),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"Pytest in src/ failed: {res.stderr}\n{res.stdout}"
    assert "passed" in res.stdout


def test_bare_pytest_from_tmp_directory():
    """Verify pytest runs when invoked from /tmp pointing to absolute test path."""
    res = subprocess.run(
        [
            str(PYTEST_BIN),
            f"--rootdir={REPO_ROOT}",
            str(REPO_ROOT / "tests" / "test_kv_cache.py"),
            "-q",
        ],
        cwd="/tmp",
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"Pytest from /tmp failed: {res.stderr}\n{res.stdout}"
    assert "passed" in res.stdout


def test_adversarial_bogus_pythonpath():
    """Verify pyproject.toml pythonpath overrides or supplements bogus PYTHONPATH."""
    bogus_env = _clean_env({"PYTHONPATH": "/nonexistent/adversarial/path:/tmp/dummy"})
    res = subprocess.run(
        [str(PYTEST_BIN), "tests/test_kv_cache.py", "-q"],
        cwd=str(REPO_ROOT),
        env=bogus_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"Pytest with bogus PYTHONPATH failed: {res.stderr}\n{res.stdout}"
    assert "passed" in res.stdout


def test_python_m_pytest_invocation():
    """Verify python -m pytest works cleanly from REPO_ROOT without PYTHONPATH."""
    res = subprocess.run(
        [str(PYTHON_BIN), "-m", "pytest", "tests/test_kv_cache.py", "-q"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"python -m pytest failed: {res.stderr}\n{res.stdout}"
    assert "passed" in res.stdout


def test_environment_variables_isolation():
    """Verify test execution does not persist environment mutations."""
    marker_key = "LLMRT_TEST_LEAK_CHECK_M3"
    assert marker_key not in os.environ

    # Run a test in subprocess that attempts to set an env var
    code = (
        "import os, sys\n"
        "os.environ['LLMRT_TEST_LEAK_CHECK_M3'] = '1'\n"
        "from llmrt.server.config import ServerConfig\n"
        "assert ServerConfig is not None\n"
    )
    res = subprocess.run(
        [str(PYTHON_BIN), "-c", code],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Subprocess failed: {res.stderr}"
    # Assert caller environment was never mutated
    assert marker_key not in os.environ


def test_socket_cleanup_after_server_shutdown():
    """Verify server release binds and leaves no lingering open listening port."""
    from llmrt.server.app import LLMRTEngine, ServerConfig, create_server

    # Find free port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    cfg = ServerConfig(host="127.0.0.1", port=port, lazy_load=True)
    engine = LLMRTEngine(cfg)
    server = create_server(cfg, engine)

    import threading
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    # Verify socket is active
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.connect(("127.0.0.1", port))

    # Shutdown
    server.shutdown()
    server.server_close()
    t.join(timeout=5)
    assert not t.is_alive()

    # Verify socket can be immediately rebound without SO_REUSEADDR error
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as rebound:
        rebound.bind(("127.0.0.1", port))
        rebound.listen(1)


def test_cross_suite_execution_order_invariance():
    """Verify running suites in alternating orders produces identical success."""
    # Order A: prefix tests then cache tests
    res_a = subprocess.run(
        [str(PYTEST_BIN), "tests/test_kv_prefix_cache.py", "tests/test_kv_cache.py", "-q"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res_a.returncode == 0, f"Order A failed: {res_a.stderr}"

    # Order B: cache tests then prefix tests
    res_b = subprocess.run(
        [str(PYTEST_BIN), "tests/test_kv_cache.py", "tests/test_kv_prefix_cache.py", "-q"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res_b.returncode == 0, f"Order B failed: {res_b.stderr}"
