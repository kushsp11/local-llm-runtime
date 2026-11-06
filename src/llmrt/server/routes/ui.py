"""Web UI route mixin."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llmrt.server.handler import OpenAIHTTPRequestHandler


class UIRoutesMixin:
    """Route mixin serving the Web UI dashboard."""

    def _handle_ui(self: OpenAIHTTPRequestHandler) -> None:
        """Serve the local Web UI dashboard."""
        from llmrt.server.web_ui import get_web_ui_html

        html = get_web_ui_html().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(html)
        self.wfile.flush()


__all__ = ["UIRoutesMixin"]
