"""Web UI Dashboard and Interactive Chat Interface for local-llm-runtime.

Loads clean static assets from disk/package, dynamically injecting system RAM limits.
"""
from __future__ import annotations

from pathlib import Path

STATIC_DIR = Path(__file__).resolve().parent / "static"


def get_system_ram_gb() -> float:
    """Detect physical RAM of current Mac in GB."""
    try:
        import os
        total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return max(16.0, round(total_bytes / (1024**3), 1))
    except Exception:
        return 64.0


def get_web_ui_html(inline: bool = True) -> str:
    """Generate HTML for the llmrt Web UI.

    Parameters
    ----------
    inline : bool
        If True (default), inlines CSS and JS for a completely self-contained,
        zero-dependency single HTML file response.
    """
    max_ram_gb = get_system_ram_gb()
    max_ram_int = int(max_ram_gb)

    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return f"<!DOCTYPE html><html><body><h1>llmrt Web UI</h1><p>Static files missing from {STATIC_DIR}</p></body></html>"

    html = index_path.read_text(encoding="utf-8")

    if inline:
        css_path = STATIC_DIR / "style.css"
        js_path = STATIC_DIR / "app.js"
        css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
        js = js_path.read_text(encoding="utf-8") if js_path.exists() else ""

        html = html.replace(
            '<link rel="stylesheet" href="/static/style.css">',
            f"<style>\n{css}\n</style>",
        )
        html = html.replace(
            '<script src="/static/app.js"></script>',
            f"<script>\n{js}\n</script>",
        )

    return (
        html.replace("__MAX_RAM_GB__", f"{max_ram_gb:.1f}")
        .replace("__MAX_RAM_INT__", str(max_ram_int))
    )
