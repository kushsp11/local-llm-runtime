"""Server route mixin package."""
from __future__ import annotations

from llmrt.server.routes.integrations import IntegrationsRoutesMixin
from llmrt.server.routes.management import ManagementRoutesMixin
from llmrt.server.routes.openai import OpenAIRoutesMixin
from llmrt.server.routes.ui import UIRoutesMixin

__all__ = [
    "OpenAIRoutesMixin",
    "IntegrationsRoutesMixin",
    "ManagementRoutesMixin",
    "UIRoutesMixin",
]
