"""M22 — OpenAI-Compatible Local HTTP Server (`llmrt serve`).

Facade re-exporting modular server components under `llmrt.server.*` for 100%
backward compatibility.
"""
from __future__ import annotations

from llmrt.server.config import ServerConfig
from llmrt.server.engine import LLMRTEngine
from llmrt.server.handler import OpenAIHTTPRequestHandler
from llmrt.server.server import create_server, run_server

__all__ = [
    "ServerConfig",
    "LLMRTEngine",
    "OpenAIHTTPRequestHandler",
    "create_server",
    "run_server",
]
