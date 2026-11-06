"""HTTP server creation, lifecycle management, and CLI runner."""
from __future__ import annotations

import http.server
import logging
import sys
from typing import Any

from llmrt.server.config import ServerConfig
from llmrt.server.engine import LLMRTEngine
from llmrt.server.handler import OpenAIHTTPRequestHandler

logger = logging.getLogger(__name__)


class ReusableThreadingServer(http.server.ThreadingHTTPServer):
    """ThreadingHTTPServer with address reuse and graceful engine cleanup."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[http.server.BaseHTTPRequestHandler],
        bind_and_activate: bool = True,
        engine: LLMRTEngine | None = None,
    ) -> None:
        self.engine = engine
        super().__init__(server_address, RequestHandlerClass, bind_and_activate=bind_and_activate)

    def server_close(self) -> None:
        if self.engine is not None and hasattr(self.engine, "stop"):
            try:
                self.engine.stop()
            except Exception:
                pass
        super().server_close()

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc_type, exc_val, _ = sys.exc_info()
        if exc_type in (BrokenPipeError, ConnectionResetError):
            return
        super().handle_error(request, client_address)


def create_server(
    config: ServerConfig,
    engine: LLMRTEngine | None = None,
    settings_manager: Any | None = None,
) -> http.server.ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    if config.host not in ("127.0.0.1", "localhost", "::1") and not config.api_key and not config.allow_unauthenticated:
        raise ValueError(
            f"Binding server to non-loopback interface '{config.host}' without authentication is prohibited for security. "
            f"Please specify an api_key or pass allow_unauthenticated=True to explicitly permit open network access."
        )

    if engine is None:
        engine = LLMRTEngine(config=config, settings_manager=settings_manager)
    elif settings_manager is not None:
        engine.settings_manager = settings_manager

    class BoundHandler(OpenAIHTTPRequestHandler):
        pass

    BoundHandler.engine = engine
    return ReusableThreadingServer((config.host, config.port), BoundHandler, engine=engine)


def run_server(config: ServerConfig, open_browser: bool = False) -> None:
    """Run the OpenAI & Anthropic-compatible HTTP server with Web UI until interrupted."""
    try:
        server = create_server(config)
    except OSError as err:
        if err.errno == 48:  # Address already in use
            alt_ports = [8080, 8001, 8081, 8888]
            server = None
            for p in alt_ports:
                try:
                    config.port = p
                    server = create_server(config)
                    print(f"ℹ️  Port 8000 was in use by another process. Automatically switched to port {p}.")
                    break
                except OSError:
                    continue
            if server is None:
                raise OSError(
                    f"Could not bind to port 8000 or alternatives ({alt_ports}). Specify an open port with --port <port>."
                ) from err
        else:
            raise

    q_info = f" | Quantization: INT{config.quant_bits}" if config.quantize_weights else ""
    spec_info = f" | Speculative Decoding (K={config.speculative_k})" if config.speculative else ""

    host_display = "localhost" if config.host in ("0.0.0.0", "127.0.0.1") else config.host
    web_url = f"http://{host_display}:{config.port}/"

    print("=" * 72)
    print("  🚀 llmrt Local LLM Runtime & Server")
    print(f"  Interactive Web UI:   {web_url}")
    print(f"  OpenAI API Base:      http://{host_display}:{config.port}/v1")
    print(f'  Claude Code Config:   export ANTHROPIC_BASE_URL="http://{host_display}:{config.port}"')
    print("  Endpoints:")
    print("    GET  /                    (Interactive Dashboard & Chat UI)")
    print("    POST /v1/chat/completions (OpenAI Chat / Codex / ChatGPT App)")
    print("    POST /v1/messages         (Anthropic Messages API for Claude Code)")
    print("    GET  /v1/models           (OpenAI Model Catalog)")
    active_desc = "None (Idle — select & load model in Web UI)" if config.lazy_load else config.model_path
    print(f"  Active Model:  {active_desc}")
    print(f"  Memory Budget: {config.device_capacity_bytes / (1024**3):.2f} GB | Mode: {config.execution_mode}{q_info}{spec_info}")
    print("=" * 72)
    if config.host not in ("127.0.0.1", "localhost", "::1") and not config.api_key:
        print("⚠️  SECURITY WARNING: Server is bound to a network interface (0.0.0.0) without an API key!")
        print("   Anyone on your local network can access models and execute inference.")
        print("   To protect your runtime, specify --api-key <secret> or bind to --host 127.0.0.1.\n")
    print("Press Ctrl+C to shut down gracefully.\n")

    if open_browser:
        try:
            import webbrowser

            webbrowser.open(web_url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        print("\nShutting down server...")
    finally:
        server.server_close()
        print("Server stopped cleanly.")


__all__ = ["ReusableThreadingServer", "create_server", "run_server"]
