"""Web UI Dashboard and Interactive Chat Interface for local-llm-runtime.

Self-contained, production-grade Single-Page Application (SPA) served directly
by the local server without external npm or node runtime dependencies.
"""
from __future__ import annotations


def get_system_ram_gb() -> float:
    """Detect physical RAM of current Mac in GB."""
    try:
        import os
        total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return max(16.0, round(total_bytes / (1024**3), 1))
    except Exception:
        return 64.0


def get_web_ui_html() -> str:
    """Generate the self-contained HTML/CSS/JS string for the llmrt Web UI."""
    max_ram_gb = get_system_ram_gb()
    max_ram_int = int(max_ram_gb)
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>llmrt — Local LLM Runtime</title>
  <style>
    :root {
      --bg: #090d16;
      --card-bg: rgba(22, 29, 47, 0.75);
      --card-border: rgba(255, 255, 255, 0.08);
      --card-border-hover: rgba(99, 102, 241, 0.4);
      --primary: #6366f1;
      --primary-hover: #4f46e5;
      --accent: #06b6d4;
      --success: #10b981;
      --success-hover: #059669;
      --danger: #ef4444;
      --danger-hover: #dc2626;
      --warning: #f59e0b;
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --code-bg: #030712;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    /* Custom Smooth Scrollbars */
    ::-webkit-scrollbar {
      width: 6px;
      height: 6px;
    }
    ::-webkit-scrollbar-track {
      background: transparent;
    }
    ::-webkit-scrollbar-thumb {
      background: rgba(255, 255, 255, 0.16);
      border-radius: 9999px;
    }
    ::-webkit-scrollbar-thumb:hover {
      background: rgba(255, 255, 255, 0.3);
    }
    * {
      scrollbar-width: thin;
      scrollbar-color: rgba(255, 255, 255, 0.16) transparent;
    }

    html, body {
      height: 100%;
      overflow: hidden;
      font-family: var(--font-sans);
      background: radial-gradient(circle at 15% 15%, #131b2e 0%, var(--bg) 100%);
      color: var(--text);
    }

    body {
      display: flex;
      flex-direction: column;
    }

    /* Header */
    header {
      height: 60px;
      flex-shrink: 0;
      border-bottom: 1px solid var(--card-border);
      background: rgba(9, 13, 22, 0.85);
      backdrop-filter: blur(12px);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 24px;
      z-index: 20;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      font-weight: 700;
      font-size: 1.15rem;
      letter-spacing: -0.02em;
    }

    .brand-logo {
      width: 28px;
      height: 28px;
      border-radius: 8px;
      background: linear-gradient(135deg, var(--primary), var(--accent));
      display: flex;
      align-items: center;
      justify-content: center;
      color: #fff;
      font-size: 14px;
      font-weight: 900;
      box-shadow: 0 0 16px rgba(99, 102, 241, 0.4);
    }

    .status-badge {
      display: flex;
      align-items: center;
      gap: 7px;
      padding: 4px 12px;
      border-radius: 9999px;
      font-size: 0.78rem;
      font-weight: 600;
      transition: all 0.2s ease;
    }

    .status-badge.loaded {
      background: rgba(16, 185, 129, 0.12);
      border: 1px solid rgba(16, 185, 129, 0.3);
      color: #34d399;
    }

    .status-badge.unloaded {
      background: rgba(148, 163, 184, 0.1);
      border: 1px solid rgba(148, 163, 184, 0.25);
      color: #94a3b8;
    }

    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
    }

    .status-badge.loaded .status-dot {
      background: #10b981;
      box-shadow: 0 0 8px #10b981;
      animation: pulse 2s infinite;
    }

    .status-badge.unloaded .status-dot {
      background: #64748b;
      box-shadow: none;
      animation: none;
    }

    /* Top Navigation Tabs */
    .top-nav-tabs {
      display: flex;
      align-items: center;
      gap: 6px;
      background: rgba(255, 255, 255, 0.04);
      padding: 4px;
      border-radius: 10px;
      border: 1px solid var(--card-border);
    }

    .nav-tab {
      background: transparent;
      border: 1px solid transparent;
      color: var(--text-muted);
      font-size: 0.84rem;
      font-weight: 600;
      padding: 6px 14px;
      border-radius: 7px;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 7px;
      transition: all 0.2s ease;
    }

    .nav-tab:hover {
      color: #fff;
      background: rgba(255, 255, 255, 0.05);
    }

    .nav-tab.active {
      background: rgba(99, 102, 241, 0.2);
      color: #c7d2fe;
      border-color: rgba(99, 102, 241, 0.45);
      box-shadow: 0 2px 8px rgba(99, 102, 241, 0.25);
    }

    .main-view-panel {
      display: flex;
      flex-direction: column;
      flex: 1;
      height: 100%;
      overflow: hidden;
    }

    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.5; transform: scale(0.9); }
    }

    .header-actions {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    button {
      cursor: pointer;
      font-family: inherit;
      border: none;
      outline: none;
      transition: all 0.15s ease;
    }

    .btn-secondary {
      background: rgba(255, 255, 255, 0.05);
      color: var(--text);
      border: 1px solid var(--card-border);
      padding: 6px 14px;
      border-radius: 8px;
      font-size: 0.85rem;
      font-weight: 500;
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .btn-secondary:hover {
      background: rgba(255, 255, 255, 0.1);
      border-color: var(--card-border-hover);
    }

    .btn-primary {
      background: linear-gradient(135deg, var(--primary), #4338ca);
      color: #fff;
      padding: 8px 18px;
      border-radius: 8px;
      font-size: 0.9rem;
      font-weight: 600;
      box-shadow: 0 2px 10px rgba(99, 102, 241, 0.3);
    }
    .btn-primary:hover:not(:disabled) {
      background: linear-gradient(135deg, var(--primary-hover), var(--primary));
      transform: translateY(-1px);
    }
    .btn-primary:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }

    .btn-load {
      background: linear-gradient(135deg, #10b981, #059669);
      color: #fff;
      padding: 10px 16px;
      border-radius: 8px;
      font-size: 0.92rem;
      font-weight: 600;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      box-shadow: 0 2px 12px rgba(16, 185, 129, 0.35);
      width: 100%;
    }
    .btn-load:hover:not(:disabled) {
      background: linear-gradient(135deg, #059669, #047857);
      transform: translateY(-1px);
    }
    .btn-load:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }

    .btn-unload {
      background: rgba(239, 68, 68, 0.12);
      color: #f87171;
      border: 1px solid rgba(239, 68, 68, 0.3);
      padding: 8px 16px;
      border-radius: 8px;
      font-size: 0.88rem;
      font-weight: 600;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      width: 100%;
    }
    .btn-unload:hover:not(:disabled) {
      background: rgba(239, 68, 68, 0.22);
      border-color: rgba(239, 68, 68, 0.5);
      color: #fca5a5;
    }
    .btn-unload:disabled {
      opacity: 0.35;
      cursor: not-allowed;
      border-color: rgba(255, 255, 255, 0.08);
      color: var(--text-muted);
    }

    /* Main Container */
    .app-body {
      display: flex;
      flex: 1;
      height: calc(100% - 60px);
      min-height: 0;
      overflow: hidden;
    }

    /* Sidebar / Settings Drawer */
    aside {
      width: 390px;
      min-width: 360px;
      border-right: 1px solid var(--card-border);
      background: rgba(15, 21, 37, 0.7);
      backdrop-filter: blur(12px);
      display: flex;
      flex-direction: column;
      height: 100%;
      min-height: 0;
      overflow: hidden;
      position: relative;
    }

    .sidebar-scrollable {
      flex: 1;
      overflow-y: auto;
      min-height: 0;
      display: flex;
      flex-direction: column;
      gap: 16px;
      padding: 20px;
      overscroll-behavior: contain;
    }

    .sidebar-section-title {
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--accent);
      font-weight: 700;
      margin-bottom: 4px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }

    .control-group {
      display: flex;
      flex-direction: column;
      gap: 4px;
      padding: 10px 12px;
      background: rgba(0, 0, 0, 0.2);
      border: 1px solid var(--card-border);
      border-radius: 8px;
    }

    .control-label {
      font-size: 0.85rem;
      color: var(--text);
      font-weight: 600;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .control-val {
      color: var(--accent);
      font-weight: 700;
      font-family: var(--font-mono);
      font-size: 0.85rem;
    }

    .control-help {
      font-size: 0.74rem;
      color: var(--text-muted);
      line-height: 1.35;
      margin-bottom: 6px;
    }

    select, input[type="text"] {
      width: 100%;
      background: rgba(0, 0, 0, 0.4);
      border: 1px solid var(--card-border);
      border-radius: 6px;
      color: var(--text);
      padding: 8px 10px;
      font-size: 0.85rem;
      outline: none;
    }
    select:focus, input[type="text"]:focus {
      border-color: var(--primary);
      box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.2);
    }

    input[type="range"] {
      -webkit-appearance: none;
      width: 100%;
      height: 6px;
      background: rgba(255, 255, 255, 0.12);
      border-radius: 3px;
      outline: none;
      margin: 4px 0;
    }
    input[type="range"]::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 16px;
      height: 16px;
      border-radius: 50%;
      background: var(--primary);
      cursor: pointer;
      box-shadow: 0 0 8px rgba(99, 102, 241, 0.6);
    }

    #models-list {
      max-height: 240px;
      overflow-y: auto;
      overscroll-behavior: contain;
      display: flex;
      flex-direction: column;
      gap: 8px;
      margin-top: 8px;
      padding-right: 4px;
    }

    .model-card {
      padding: 10px 12px;
      background: rgba(0, 0, 0, 0.25);
      border: 1px solid var(--card-border);
      border-radius: 8px;
      cursor: pointer;
      transition: all 0.15s ease;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .model-card:hover {
      border-color: var(--card-border-hover);
      background: rgba(99, 102, 241, 0.06);
    }
    .model-card.active {
      border-color: var(--primary);
      background: rgba(99, 102, 241, 0.14);
    }
    .model-card.is-resident {
      border-color: var(--success);
      background: rgba(16, 185, 129, 0.08);
    }

    .model-card-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .model-title {
      font-size: 0.88rem;
      font-weight: 600;
      color: var(--text);
      word-break: break-all;
    }
    .model-meta {
      font-size: 0.74rem;
      color: var(--text-muted);
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }
    .meta-tag {
      background: rgba(255, 255, 255, 0.06);
      padding: 2px 6px;
      border-radius: 4px;
    }
    .meta-tag.moe {
      background: rgba(6, 182, 212, 0.15);
      color: var(--accent);
      font-weight: 600;
    }
    .meta-tag.resident {
      background: rgba(16, 185, 129, 0.2);
      color: #34d399;
      font-weight: 600;
    }
    .meta-tag.unsupported {
      background: rgba(239, 68, 68, 0.2);
      color: #f87171;
      font-weight: 600;
    }
    .meta-tag.ssm {
      background: rgba(168, 85, 247, 0.2);
      color: #c084fc;
      font-weight: 600;
    }

    /* Collapsible Thought Process Box (Reasoning Models) */
    .thought-box {
      margin: 8px 0 12px 0;
      border-radius: 8px;
      background: rgba(30, 41, 59, 0.55);
      border: 1px solid rgba(148, 163, 184, 0.22);
      overflow: hidden;
      font-size: 0.82rem;
    }
    .thought-box summary {
      padding: 7px 12px;
      font-size: 0.78rem;
      font-weight: 600;
      color: #94a3b8;
      cursor: pointer;
      background: rgba(15, 23, 42, 0.5);
      display: flex;
      align-items: center;
      gap: 6px;
      user-select: none;
      transition: background 0.15s ease, color 0.15s ease;
    }
    .thought-box summary:hover {
      background: rgba(30, 41, 59, 0.8);
      color: #cbd5e1;
    }
    .thought-box .thought-content {
      padding: 10px 14px;
      color: #94a3b8;
      line-height: 1.55;
      border-top: 1px solid rgba(148, 163, 184, 0.15);
      background: rgba(15, 23, 42, 0.35);
      white-space: pre-wrap;
      max-height: 220px;
      overflow-y: auto;
      font-family: inherit;
    }
    .thought-box summary .thinking-dot {
      display: inline-block;
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: #a855f7;
      animation: pulse-dot 1.2s infinite ease-in-out;
    }
    @keyframes pulse-dot {
      0%, 100% { transform: scale(0.8); opacity: 0.5; }
      50% { transform: scale(1.3); opacity: 1; }
    }

    /* Pinned Action Bar at Bottom of Sidebar */
    .sidebar-actions-panel {
      flex-shrink: 0;
      padding: 16px 20px;
      border-top: 1px solid var(--card-border);
      background: rgba(10, 15, 28, 0.95);
      backdrop-filter: blur(12px);
      display: flex;
      flex-direction: column;
      gap: 8px;
      box-shadow: 0 -8px 24px rgba(0, 0, 0, 0.35);
      z-index: 10;
    }

    .memory-status-text {
      font-size: 0.76rem;
      text-align: center;
      color: var(--text-muted);
      font-family: var(--font-mono);
    }

    /* Main Chat Section */
    main {
      flex: 1;
      display: flex;
      flex-direction: column;
      height: 100%;
      min-height: 0;
      min-width: 0;
      position: relative;
      overflow: hidden;
    }

    .chat-messages {
      flex: 1;
      overflow-y: auto;
      padding: 24px 32px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      min-height: 0;
      overscroll-behavior: contain;
    }

    .message {
      display: flex;
      flex-direction: column;
      max-width: 85%;
      gap: 6px;
    }
    .message.user {
      align-self: flex-end;
    }
    .message.assistant {
      align-self: flex-start;
      max-width: 90%;
    }

    .bubble {
      padding: 14px 18px;
      border-radius: 14px;
      font-size: 0.95rem;
      line-height: 1.6;
      word-break: break-word;
    }
    .message.user .bubble {
      background: linear-gradient(135deg, var(--primary), #4338ca);
      color: #fff;
      border-bottom-right-radius: 4px;
    }
    .message.assistant .bubble {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      color: var(--text);
      border-bottom-left-radius: 4px;
    }

    .bubble.notice-box {
      border-left: 3px solid var(--warning);
      background: rgba(245, 158, 11, 0.08);
      font-size: 0.9rem;
    }

    .telemetry-bar {
      font-size: 0.75rem;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      gap: 10px;
      font-family: var(--font-mono);
      padding: 0 4px;
    }
    .telemetry-pill {
      background: rgba(255, 255, 255, 0.04);
      padding: 2px 6px;
      border-radius: 4px;
    }

    /* Code Blocks */
    pre {
      background: var(--code-bg);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 8px;
      padding: 14px;
      margin: 10px 0;
      overflow-x: auto;
      font-family: var(--font-mono);
      font-size: 0.85rem;
      position: relative;
    }
    code {
      font-family: var(--font-mono);
      font-size: 0.88em;
      background: rgba(255, 255, 255, 0.08);
      padding: 2px 5px;
      border-radius: 4px;
    }
    pre code {
      background: transparent;
      padding: 0;
    }

    .copy-code-btn {
      position: absolute;
      top: 8px;
      right: 8px;
      background: rgba(255, 255, 255, 0.1);
      color: var(--text-muted);
      border: none;
      padding: 4px 8px;
      border-radius: 4px;
      font-size: 0.75rem;
    }
    .copy-code-btn:hover {
      background: rgba(255, 255, 255, 0.2);
      color: #fff;
    }

    /* Input Footer */
    .chat-input-bar {
      flex-shrink: 0;
      padding: 16px 32px 24px;
      background: rgba(9, 13, 22, 0.85);
      backdrop-filter: blur(12px);
      border-top: 1px solid var(--card-border);
    }

    .input-box-wrapper {
      display: flex;
      gap: 10px;
      background: rgba(0, 0, 0, 0.4);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 10px 14px;
      align-items: flex-end;
    }
    .input-box-wrapper:focus-within {
      border-color: var(--primary);
      box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25);
    }

    textarea {
      flex: 1;
      background: transparent;
      border: none;
      outline: none;
      color: var(--text);
      font-family: inherit;
      font-size: 0.95rem;
      resize: none;
      min-height: 24px;
      max-height: 160px;
      line-height: 1.5;
    }

    /* Modal */
    .modal-overlay {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.7);
      backdrop-filter: blur(8px);
      z-index: 100;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 20px;
    }
    .modal-overlay.active {
      display: flex;
    }

    .modal-card {
      background: #111827;
      border: 1px solid var(--card-border);
      border-radius: 16px;
      width: 100%;
      max-width: 680px;
      max-height: 90vh;
      overflow-y: auto;
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 18px;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.6);
    }

    .modal-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .modal-title {
      font-size: 1.25rem;
      font-weight: 700;
    }

    .tabs {
      display: flex;
      gap: 8px;
      border-bottom: 1px solid var(--card-border);
      padding-bottom: 8px;
    }
    .tab-btn {
      background: transparent;
      color: var(--text-muted);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 0.88rem;
      font-weight: 600;
    }
    .tab-btn.active {
      background: rgba(99, 102, 241, 0.15);
      color: var(--primary);
    }

    .tab-content {
      display: none;
      flex-direction: column;
      gap: 12px;
      font-size: 0.9rem;
      line-height: 1.5;
    }
    .tab-content.active {
      display: flex;
    }

    /* Hugging Face Downloader UI */
    .hf-model-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
      gap: 12px;
      max-height: 52vh;
      overflow-y: auto;
      padding-right: 4px;
    }
    .hf-model-card {
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--card-border);
      border-radius: 10px;
      padding: 14px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 10px;
      transition: all 0.2s ease;
    }
    .hf-model-card:hover {
      border-color: rgba(167, 139, 250, 0.5);
      background: rgba(255, 255, 255, 0.05);
    }
    .hf-card-badge {
      font-size: 0.68rem;
      font-weight: 700;
      text-transform: uppercase;
      padding: 2px 6px;
      border-radius: 4px;
      background: rgba(167, 139, 250, 0.2);
      color: #c4b5fd;
    }
    .download-progress-container {
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid rgba(167, 139, 250, 0.35);
      border-radius: 10px;
      padding: 14px;
      margin-bottom: 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .progress-bar-bg {
      width: 100%;
      height: 8px;
      background: rgba(255, 255, 255, 0.1);
      border-radius: 4px;
      overflow: hidden;
    }
    .progress-bar-fill {
      height: 100%;
      background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899);
      width: 0%;
      transition: width 0.3s ease;
    }
  </style>
</head>
<body>

  <!-- Top Navigation Header -->
  <header>
    <div class="brand">
      <div class="brand-logo">λ</div>
      <span>local-llm-runtime</span>
      <div id="status-badge" class="status-badge unloaded">
        <div class="status-dot"></div>
        <span id="active-model-badge">Checking status...</span>
      </div>
    </div>

    <div class="top-nav-tabs">
      <button id="nav-btn-chat" class="nav-tab active" onclick="switchMainView('chat')">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>
        <span>Chat &amp; Playground</span>
      </button>
      <button id="nav-btn-benchmark" class="nav-tab" onclick="switchMainView('benchmark')">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"></path></svg>
        <span>⚡ Benchmarks</span>
      </button>
      <button id="nav-btn-downloads" class="nav-tab" onclick="switchMainView('downloads')">
        <span>🤗</span>
        <span>Model Downloads</span>
      </button>
    </div>

    <div class="header-actions">
      <div id="status-model-badge" style="display: flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 6px; font-size: 0.72rem; background: rgba(148, 163, 184, 0.1); border: 1px solid rgba(148, 163, 184, 0.2);">
        <span id="model-dot" style="width: 8px; height: 8px; border-radius: 50%; background: #94a3b8; display: inline-block;"></span>
        <span id="model-status-label" style="font-weight: 600;">Idle / No Model Loaded</span>
      </div>
      <div id="live-telem-pill" style="display: flex; gap: 8px; align-items: center; background: rgba(255, 255, 255, 0.05); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 6px; padding: 4px 10px; font-size: 0.72rem; color: #94a3b8;">
        <span id="telem-ram">⚡ Device: 0.0 / 2.0 GB</span>
        <span style="opacity: 0.3;">|</span>
        <span id="telem-kv">📦 KV: 0 MB</span>
        <span style="opacity: 0.3;">|</span>
        <span id="telem-sys">🖥️ Mac: __MAX_RAM_INT__ GB</span>
      </div>
      <button class="btn-secondary" onclick="openIntegrationModal()">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"></path><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"></path></svg>
        Connect Claude Code / Codex / Apps
      </button>
      <button class="btn-secondary" onclick="resetChat()">Clear Chat</button>
    </div>
  </header>

  <!-- App Layout -->
  <div class="app-body">

    <!-- Configuration Drawer -->
    <aside>
      <div class="sidebar-scrollable">
        <!-- Section 1: Choose Model -->
        <div>
          <div class="sidebar-section-title">
            <span>1. Choose Local Model</span>
            <div style="display: flex; gap: 8px; align-items: center;">
              <span style="font-size: 0.72rem; cursor: pointer; color: var(--accent); text-transform: none; font-weight: 500;" onclick="loadDiscoveredModels()">↻ Rescan</span>
              <span style="font-size: 0.72rem; cursor: pointer; color: #a78bfa; text-transform: none; font-weight: 600;" onclick="switchMainView('downloads')">🤗 Download</span>
            </div>
          </div>
          <div id="models-list">
            <div style="font-size: 0.8rem; color: var(--text-muted);">Scanning local storage...</div>
          </div>
          <button type="button" class="btn" style="margin-top: 8px; width: 100%; background: rgba(167, 139, 250, 0.12); border: 1px dashed rgba(167, 139, 250, 0.35); color: #c4b5fd; font-size: 0.76rem; padding: 7px 10px; display: flex; align-items: center; justify-content: center; gap: 6px; cursor: pointer; border-radius: 6px;" onclick="switchMainView('downloads')">
            <span>🤗 Download from Hugging Face</span>
          </button>
        </div>

        <!-- Section 2: Memory & Settings Profiles -->
        <div style="display: flex; flex-direction: column; gap: 10px;">
          <div class="sidebar-section-title">2. Memory & Speed Settings</div>

          <!-- Named Profiles Management -->
          <div class="control-group" style="background: rgba(99, 102, 241, 0.08); padding: 10px; border-radius: 8px; border: 1px solid rgba(99, 102, 241, 0.2);">
            <div class="control-label">
              <span style="font-weight: 600; color: #a5b4fc;">📁 Settings Profile</span>
              <span id="active-profile-badge" style="font-size: 0.68rem; padding: 2px 6px; background: rgba(99, 102, 241, 0.3); border-radius: 4px; color: #e0e7ff;">default</span>
            </div>
            <div style="display: flex; gap: 6px; margin-top: 6px;">
              <select id="profile-select" onchange="switchProfile(this.value)" style="flex: 1; padding: 5px 8px; font-size: 0.76rem; background: rgba(0,0,0,0.35); border: 1px solid var(--card-border); color: #fff; border-radius: 6px;">
                <option value="default">Balanced (Default)</option>
                <option value="low_memory">Low Memory (1.0 GB Strict)</option>
                <option value="performance">High Performance (8.0 GB)</option>
              </select>
              <button type="button" class="btn-secondary" style="font-size: 0.72rem; padding: 4px 8px;" onclick="promptNewProfile()" title="Create New Profile">➕</button>
              <button type="button" class="btn-secondary" style="font-size: 0.72rem; padding: 4px 8px;" onclick="saveCurrentProfile()" title="Save Current Profile">💾</button>
              <button type="button" class="btn-secondary" style="font-size: 0.72rem; padding: 4px 8px;" onclick="deleteCurrentProfile()" title="Delete Profile">🗑️</button>
            </div>
            <div id="profile-desc" style="font-size: 0.68rem; color: var(--text-muted); margin-top: 4px;">Standard balanced settings for streaming</div>
          </div>

          <!-- Runtime Device Memory Limit -->
          <div class="control-group">
            <div class="control-label" title="RAM Limit (Unified Memory)">
              <span>Runtime Device Memory Limit</span>
              <span class="control-val" id="budget-gb-val">2.00 GB</span>
            </div>
            <div class="control-help">
              Runtime accelerator device-memory limit (RAM Limit (Unified Memory) ceiling). Model weights and staging buffers are strictly bounded by this limit via dynamic demand streaming and eviction (NOT disk storage or total system RAM).
            </div>
            <input type="range" id="budget-gb" min="0.5" max="__MAX_RAM_GB__" step="0.5" value="2.00" oninput="updateBudgetVal(this.value)">
            <div style="display: flex; gap: 5px; margin-top: 6px; flex-wrap: wrap;">
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setBudget(1.0)">1 GB</button>
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setBudget(2.0)">2 GB</button>
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setBudget(4.0)">4 GB</button>
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setBudget(8.0)">8 GB</button>
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setBudget(16.0)">16 GB</button>
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setBudget(__MAX_RAM_GB__)">Max (__MAX_RAM_INT__ GB)</button>
            </div>
          </div>

          <!-- Chat History Memory / KV Budget -->
          <div class="control-group">
            <div class="control-label" title="Chat History Memory">
              <span>Chat History Memory (KV Budget)</span>
              <span class="control-val" id="kv-budget-val">256 MB</span>
            </div>
            <div class="control-help">
              Separate KV-cache budget for conversation history and attention key-value states. This is accounted separately from streamed model weights; both use the Mac's unified memory.
            </div>
            <input type="range" id="kv-budget-mb" min="16.0" max="4096.0" step="16.0" value="256.0" oninput="updateKvVal(this.value)">
            <div style="display: flex; gap: 5px; margin-top: 6px; flex-wrap: wrap;">
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setKvBudget(64)">64 MB</button>
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setKvBudget(128)">128 MB</button>
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setKvBudget(256)">256 MB</button>
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setKvBudget(512)">512 MB</button>
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setKvBudget(1024)">1 GB</button>
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 7px; border-radius: 4px;" onclick="setKvBudget(2048)">2 GB</button>
            </div>
          </div>

          <!-- Execution Mode / Performance Profile -->
          <div class="control-group">
            <div class="control-label" title="Performance Profile">
              <span>Performance Profile (Execution Mode)</span>
            </div>
            <div class="control-help">Weight loading and staging strategy for Apple Silicon GPU:</div>
            <select id="execution-mode">
              <option value="adaptive" selected>Adaptive (Fast & Balanced — Recommended)</option>
              <option value="pipelined">Pipelined (Double-Buffered GPU Streaming)</option>
              <option value="segmented">Segmented (Strict Low-RAM Budget)</option>
            </select>
          </div>

          <!-- Weight Quantization -->
          <div class="control-group" style="background: rgba(255,255,255,0.02); padding: 8px; border-radius: 6px; border: 1px solid var(--card-border);">
            <div class="control-label">
              <label style="display: flex; align-items: center; gap: 8px; cursor: pointer; user-select: none;">
                <input type="checkbox" id="quantize-toggle" onchange="toggleQuantControls(this.checked)" style="accent-color: var(--accent);">
                <span>⚡ Weight Quantization</span>
              </label>
            </div>
            <div class="control-help">Group-wise in-memory quantization reduces memory bandwidth and device footprint.</div>
            <div id="quant-controls-box" style="display: none; margin-top: 8px; gap: 8px; flex-direction: column;">
              <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="font-size: 0.72rem; color: var(--text-muted);">Precision:</span>
                <select id="quant-bits-select" style="font-size: 0.72rem; padding: 2px 6px; background: rgba(0,0,0,0.3); border: 1px solid var(--card-border); color: #fff; border-radius: 4px;">
                  <option value="4" selected>INT4 (Fastest, Minimal Footprint)</option>
                  <option value="8">INT8 (Higher Precision)</option>
                </select>
              </div>
              <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="font-size: 0.72rem; color: var(--text-muted);">Group Size:</span>
                <select id="quant-group-select" style="font-size: 0.72rem; padding: 2px 6px; background: rgba(0,0,0,0.3); border: 1px solid var(--card-border); color: #fff; border-radius: 4px;">
                  <option value="32">32</option>
                  <option value="64" selected>64 (Recommended)</option>
                  <option value="128">128</option>
                </select>
              </div>
            </div>
          </div>

          <!-- Speculative Decoding -->
          <div class="control-group" style="background: rgba(255,255,255,0.02); padding: 8px; border-radius: 6px; border: 1px solid var(--card-border);">
            <div class="control-label">
              <label style="display: flex; align-items: center; gap: 8px; cursor: pointer; user-select: none;">
                <input type="checkbox" id="speculative-toggle" onchange="toggleSpecControls(this.checked)" style="accent-color: var(--primary);">
                <span>🚀 Speculative Decoding (Prompt-Lookup)</span>
              </label>
            </div>
            <div class="control-help">Accelerates token generation by drafting $K$ candidate tokens via prompt n-grams.</div>
            <div id="spec-controls-box" style="display: none; margin-top: 8px; justify-content: space-between; align-items: center;">
              <span style="font-size: 0.72rem; color: var(--text-muted);">Draft Tokens (K):</span>
              <select id="spec-k-select" style="font-size: 0.72rem; padding: 2px 6px; background: rgba(0,0,0,0.3); border: 1px solid var(--card-border); color: #fff; border-radius: 4px;">
                <option value="2">K = 2</option>
                <option value="4" selected>K = 4 (Recommended)</option>
                <option value="8">K = 8</option>
              </select>
            </div>
          </div>

          <!-- Word Variety (Anti-Repetition) -->
          <div class="control-group">
            <div class="control-label" title="Word Variety (Anti-Repetition)">
              <span>Word Variety (Anti-Repetition)</span>
              <span class="control-val" id="rep-penalty-val">1.15</span>
            </div>
            <div class="control-help">Prevents the model from repeating words or phrases (1.15 recommended).</div>
            <input type="range" id="rep-penalty" min="1.0" max="1.4" step="0.05" value="1.15" oninput="updateRepVal(this.value)">
          </div>

          <!-- Model Lifecycle & Pinning -->
          <div class="control-group">
            <div class="control-label">
              <span>Memory Persistence &amp; Pinning</span>
            </div>
            <div class="control-help">Prevent automatic model unload after inactivity. Individual weights may still be streamed and evicted to stay within the device memory limit.</div>
            <div style="display: flex; flex-direction: column; gap: 8px; margin-top: 6px;">
              <label style="display: flex; align-items: center; gap: 8px; font-size: 0.78rem; color: var(--text-color); cursor: pointer;">
                <input type="checkbox" id="pin-model-toggle" style="accent-color: var(--accent);">
                <span>📌 Keep Model Loaded While Idle</span>
              </label>
              <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px;">
                <span style="font-size: 0.72rem; color: var(--text-muted);">Auto-Unload if Idle:</span>
                <select id="idle-ttl-select" style="font-size: 0.72rem; padding: 3px 6px; background: rgba(0,0,0,0.25); color: var(--text-color); border: 1px solid var(--card-border); border-radius: 4px;">
                  <option value="0" selected>Disabled (Keep loaded)</option>
                  <option value="5">5 Minutes</option>
                  <option value="15">15 Minutes</option>
                  <option value="30">30 Minutes</option>
                  <option value="60">1 Hour</option>
                </select>
              </div>
            </div>
          </div>

          <!-- Save per-model checkbox -->
          <div style="display: flex; align-items: center; gap: 6px; margin-top: 2px;">
            <label style="display: flex; align-items: center; gap: 6px; font-size: 0.72rem; color: #a5b4fc; cursor: pointer;">
              <input type="checkbox" id="save-model-settings-toggle" checked style="accent-color: var(--accent);">
              <span>Persist these settings for this model across restarts</span>
            </label>
          </div>
        </div>
      </div>

      <!-- Pinned Action Bar at Bottom of Sidebar -->
      <div class="sidebar-actions-panel">
        <button id="load-btn" class="btn-load" onclick="loadModel()">
          ⚡ Load Model
        </button>
        <button id="unload-btn" class="btn-unload" onclick="unloadModel()" disabled>
          ⏹ Unload Model (Free RAM)
        </button>
        <div id="memory-status-text" class="memory-status-text">
          ⚪ Idle — 0 MB RAM in use
        </div>
      </div>
    </aside>

    <!-- Main Content Area -->
    <main>
      <!-- View 1: Interactive Chat Playground -->
      <div id="main-view-chat" class="main-view-panel">
        <div class="chat-messages" id="chat-messages">
          <div class="message assistant">
            <div class="bubble">
              <strong>Welcome to local-llm-runtime.</strong><br><br>
              To keep your Mac fast and save memory, no models run in the background automatically.<br><br>
              <strong>To begin:</strong><br>
              1. Select a model from the list on the left (or download one from the <strong>🤗 Model Downloads</strong> tab).<br>
              2. Adjust your <strong>RAM Limit</strong> if needed (up to your full Mac memory).<br>
              3. Click <strong style="color: #34d399;">⚡ Load Model</strong> to load it into memory and chat!
            </div>
          </div>
        </div>

        <!-- Input Bar -->
        <div class="chat-input-bar">
          <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; flex-wrap: wrap; gap: 8px;">
            <div style="display: flex; align-items: center; gap: 10px;">
              <label style="display: flex; align-items: center; gap: 6px; font-size: 0.76rem; color: var(--text-color); cursor: pointer; user-select: none;">
                <input type="checkbox" id="chat-thinking-toggle" checked style="accent-color: #8b5cf6;">
                <span>🧠 Thinking / Reasoning Mode</span>
              </label>
            </div>
            <div style="display: flex; align-items: center; gap: 6px;">
              <span style="font-size: 0.72rem; color: var(--text-muted);">Max Tokens:</span>
              <select id="chat-max-tokens" style="font-size: 0.72rem; padding: 2px 6px; background: rgba(0,0,0,0.3); color: var(--text-color); border: 1px solid var(--card-border); border-radius: 4px;">
                <option value="256">256 (Fast)</option>
                <option value="512">512</option>
                <option value="1024" selected>1024 (Recommended)</option>
                <option value="2048">2048 (Deep Reasoning)</option>
                <option value="4096">4096 (Maximum)</option>
              </select>
            </div>
          </div>
          <div class="input-box-wrapper">
            <textarea
              id="chat-input"
              rows="1"
              placeholder="Type your message or prompt... (Shift+Enter for new line)"
              onkeydown="handleKeyDown(event)"
              oninput="autoResize(this)"
            ></textarea>
            <button id="send-btn" class="btn-primary" onclick="sendMessage()">Send</button>
          </div>
        </div>
      </div>

      <!-- View 2: Dedicated Benchmark Hub (Inspired by oMLX) -->
      <div id="main-view-benchmark" class="main-view-panel" style="display: none; padding: 24px 32px; overflow-y: auto;">
        <div style="max-width: 980px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; width: 100%;">
          <!-- Header -->
          <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px;">
            <div>
              <h2 style="font-size: 1.35rem; font-weight: 700; color: #f8fafc; margin-bottom: 4px; display: flex; align-items: center; gap: 10px;">
                <span>⚡</span> Apple Silicon Inference Benchmark
              </h2>
              <p style="font-size: 0.85rem; color: var(--text-muted);">
                Benchmark Time-To-First-Token (TTFT), prompt prefill throughput, decode generation speed, and peak memory footprint.
              </p>
            </div>
            <div id="bench-active-model-tag" style="padding: 6px 12px; background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 6px; font-size: 0.78rem; color: #6ee7b7; font-weight: 600;">
              Active Model: None
            </div>
          </div>

          <!-- KPI Cards Grid -->
          <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px;">
            <div style="background: rgba(255,255,255,0.03); border: 1px solid var(--card-border); border-radius: 10px; padding: 16px;">
              <div style="font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-muted); margin-bottom: 6px;">🏎️ Time To First Token (TTFT)</div>
              <div id="bench-stat-ttft" style="font-size: 1.6rem; font-weight: 800; color: #38bdf8;">-- <span style="font-size: 0.9rem; font-weight: 500;">ms</span></div>
              <div id="bench-stat-ttft-desc" style="font-size: 0.7rem; color: #64748b; margin-top: 4px;">Prompt ingestion &amp; graph dispatch</div>
            </div>

            <div style="background: rgba(255,255,255,0.03); border: 1px solid var(--card-border); border-radius: 10px; padding: 16px;">
              <div style="font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-muted); margin-bottom: 6px;">🚀 Prefill Throughput</div>
              <div id="bench-stat-prefill" style="font-size: 1.6rem; font-weight: 800; color: #a78bfa;">-- <span style="font-size: 0.9rem; font-weight: 500;">tok/s</span></div>
              <div id="bench-stat-prefill-desc" style="font-size: 0.7rem; color: #64748b; margin-top: 4px;">Context reading speed</div>
            </div>

            <div style="background: rgba(255,255,255,0.03); border: 1px solid var(--card-border); border-radius: 10px; padding: 16px;">
              <div style="font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-muted); margin-bottom: 6px;">⚡ Generation Speed</div>
              <div id="bench-stat-decode" style="font-size: 1.6rem; font-weight: 800; color: #34d399;">-- <span style="font-size: 0.9rem; font-weight: 500;">tok/s</span></div>
              <div id="bench-stat-decode-desc" style="font-size: 0.7rem; color: #64748b; margin-top: 4px;">Continuous token output rate</div>
            </div>

            <div style="background: rgba(255,255,255,0.03); border: 1px solid var(--card-border); border-radius: 10px; padding: 16px;">
              <div style="font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-muted); margin-bottom: 6px;">🧠 Peak RAM / Footprint</div>
              <div id="bench-stat-mem" style="font-size: 1.6rem; font-weight: 800; color: #fbbf24;">-- <span style="font-size: 0.9rem; font-weight: 500;">GB</span></div>
              <div id="bench-stat-mem-desc" style="font-size: 0.7rem; color: #64748b; margin-top: 4px;">Unified Memory peak usage</div>
            </div>
          </div>

          <!-- Benchmark Config & Controls Card -->
          <div style="background: rgba(255, 255, 255, 0.03); border: 1px solid var(--card-border); border-radius: 12px; padding: 20px; display: flex; flex-direction: column; gap: 14px;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
              <span style="font-size: 0.88rem; font-weight: 600; color: #f1f5f9;">Test Workload Presets:</span>
              <div style="display: flex; gap: 6px; flex-wrap: wrap;">
                <button type="button" class="btn-secondary" style="font-size: 0.72rem; padding: 4px 10px;" onclick="selectBenchmarkPreset('speed')">⚡ Quick Speed (50 tokens)</button>
                <button type="button" class="btn-secondary" style="font-size: 0.72rem; padding: 4px 10px;" onclick="selectBenchmarkPreset('coding')">💻 Python Coding (100 tokens)</button>
                <button type="button" class="btn-secondary" style="font-size: 0.72rem; padding: 4px 10px;" onclick="selectBenchmarkPreset('longqa')">📚 Long Context QA (250 tokens)</button>
                <button type="button" class="btn-secondary" style="font-size: 0.72rem; padding: 4px 10px;" onclick="selectBenchmarkPreset('reasoning')">🧠 Deep Reasoning (1000 tokens)</button>
                <button type="button" class="btn-secondary" style="font-size: 0.72rem; padding: 4px 10px;" onclick="selectBenchmarkPreset('full')">🏆 Full Analysis (1500 tokens)</button>
              </div>
            </div>

            <div style="display: flex; flex-direction: column; gap: 6px;">
              <label for="bench-prompt-input" style="font-size: 0.76rem; color: var(--text-muted);">Benchmark Prompt:</label>
              <textarea id="bench-prompt-input" rows="3" style="width: 100%; background: rgba(0,0,0,0.3); border: 1px solid var(--card-border); border-radius: 8px; color: #f8fafc; font-size: 0.82rem; padding: 10px; font-family: inherit; resize: vertical;">Explain the key concepts of quantum computing in simple terms with two everyday analogies.</textarea>
            </div>

            <div style="display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;">
              <div style="display: flex; align-items: center; gap: 12px;">
                <label style="font-size: 0.76rem; color: var(--text-muted);">Max Tokens: <span id="bench-tokens-val" style="color: #f8fafc; font-weight: 600;">100</span></label>
                <input type="range" id="bench-max-tokens" min="20" max="2000" step="20" value="100" oninput="document.getElementById('bench-tokens-val').innerText = this.value" style="width: 150px;">
              </div>
              <div style="display: flex; align-items: center; gap: 14px;">
                <label style="display: flex; align-items: center; gap: 6px; font-size: 0.76rem; color: var(--text-muted); cursor: pointer;" title="Skip reasoning chain and generate direct answer">
                  <input type="checkbox" id="bench-skip-think" style="accent-color: var(--accent);">
                  <span>Skip Thinking</span>
                </label>
                <label style="display: flex; align-items: center; gap: 6px; font-size: 0.76rem; color: var(--text-muted); cursor: pointer;">
                  <input type="checkbox" id="bench-warmup-toggle" checked style="accent-color: var(--accent);">
                  <span>Graph Warmup</span>
                </label>
              </div>
              <button id="bench-run-btn" class="btn-primary" style="padding: 9px 20px; font-size: 0.84rem;" onclick="runBenchmark()">
                🚀 Run Benchmark
              </button>
            </div>
          </div>

          <!-- Benchmark Output Stream Box -->
          <div id="bench-output-container" style="display: none; background: rgba(0, 0, 0, 0.35); border: 1px solid var(--card-border); border-radius: 10px; padding: 16px;">
            <div style="font-size: 0.72rem; text-transform: uppercase; color: var(--text-muted); margin-bottom: 8px;">Sample Output Preview:</div>
            <div id="bench-output-text" style="font-size: 0.82rem; color: #cbd5e1; line-height: 1.6; white-space: pre-wrap; font-family: monospace;"></div>
          </div>

          <!-- Historical Runs Comparison Table -->
          <div style="background: rgba(255, 255, 255, 0.02); border: 1px solid var(--card-border); border-radius: 12px; padding: 16px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
              <span style="font-size: 0.85rem; font-weight: 600; color: #f1f5f9;">📊 Run History &amp; Comparison</span>
              <button type="button" class="btn-secondary" style="font-size: 0.68rem; padding: 2px 8px;" onclick="clearBenchmarkHistory()">Clear History</button>
            </div>
            <div style="overflow-x: auto;">
              <table style="width: 100%; border-collapse: collapse; font-size: 0.75rem; text-align: left;">
                <thead>
                  <tr style="border-bottom: 1px solid rgba(255,255,255,0.1); color: var(--text-muted);">
                    <th style="padding: 8px 6px;">Model</th>
                    <th style="padding: 8px 6px;">Mode</th>
                    <th style="padding: 8px 6px;">TTFT</th>
                    <th style="padding: 8px 6px;">Prefill</th>
                    <th style="padding: 8px 6px;">Generation</th>
                    <th style="padding: 8px 6px;">Peak RAM</th>
                    <th style="padding: 8px 6px;">Tokens</th>
                    <th style="padding: 8px 6px;">Time</th>
                  </tr>
                </thead>
                <tbody id="bench-history-tbody">
                  <tr>
                    <td colspan="8" style="padding: 14px; text-align: center; color: var(--text-muted);">No benchmark runs yet. Click "Run Benchmark" above to test inference speed.</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

      <!-- View 3: Dedicated Model Downloads Tab -->
      <div id="main-view-downloads" class="main-view-panel" style="display: none; padding: 24px 32px; overflow-y: auto;">
        <div style="max-width: 980px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; width: 100%;">
          <!-- Hub Header -->
          <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px;">
            <div>
              <h2 style="font-size: 1.35rem; font-weight: 700; color: #f8fafc; margin-bottom: 4px; display: flex; align-items: center; gap: 10px;">
                <span>🤗</span> Apple Silicon MLX Model Downloads
              </h2>
              <p style="font-size: 0.85rem; color: var(--text-muted);">
                Download verified, 100% Apple Silicon MLX &amp; Safetensors compatible models directly to your Mac.
              </p>
            </div>
            <button class="btn-secondary" style="font-size: 0.82rem; padding: 6px 14px;" onclick="loadDiscoveredModels(); loadRecommendedHfModels();">
              ↻ Refresh Models
            </button>
          </div>

          <!-- Live Download Progress Banner -->
          <div id="main-hf-progress-banner" class="download-progress-container" style="display: none;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <div style="font-size: 0.92rem; font-weight: 600; color: #e2e8f0;" id="main-hf-progress-title">Downloading Model...</div>
              <div style="display: flex; gap: 10px; align-items: center;">
                <span style="font-size: 0.88rem; color: var(--accent); font-weight: 700;" id="main-hf-progress-stats">0%</span>
                <button class="btn-secondary" style="padding: 3px 10px; font-size: 0.74rem; color: #f87171;" onclick="cancelHfDownload()">Cancel</button>
              </div>
            </div>
            <div class="progress-bar-bg" style="height: 8px;">
              <div class="progress-bar-fill" id="main-hf-progress-bar"></div>
            </div>
            <div style="display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--text-muted);">
              <span id="main-hf-progress-file">Preparing...</span>
              <span id="main-hf-progress-speed">0 MB/s</span>
            </div>
          </div>

          <!-- Download Destination Path setting -->
          <div style="background: rgba(255, 255, 255, 0.03); border: 1px solid var(--card-border); border-radius: 10px; padding: 14px 18px; display: flex; flex-direction: column; gap: 8px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <label style="font-size: 0.82rem; font-weight: 600; color: #cbd5e1; display: flex; align-items: center; gap: 8px;">
                📁 <span>Custom Download Destination Path:</span>
              </label>
              <button type="button" class="btn-secondary" style="font-size: 0.72rem; padding: 2px 8px; border-radius: 4px;" onclick="resetHfDestPath()">Reset Default</button>
            </div>
            <input type="text" id="main-hf-dest-path-input" value="~/.lmstudio/models" placeholder="e.g. ~/.lmstudio/models or /Volumes/ExternalSSD/models" style="font-family: monospace; font-size: 0.84rem; padding: 8px 12px; background: rgba(0,0,0,0.3); border: 1px solid var(--card-border); border-radius: 6px; color: #f8fafc; width: 100%; box-sizing: border-box;" oninput="syncDestInputs(this.value)" />
            <div style="font-size: 0.75rem; color: var(--text-muted);">
              Models will be stored here and automatically scanned &amp; available in the model list upon completion.
            </div>
          </div>

          <!-- Sub Tabs: Curated vs Custom -->
          <div class="tabs" style="margin-bottom: 0;">
            <button class="tab-btn active" id="main-tab-btn-curated" onclick="switchHubTab('curated')">⭐ Verified Compatible Models</button>
            <button class="tab-btn" id="main-tab-btn-custom" onclick="switchHubTab('custom')">🔍 Download Any Hugging Face Repo ID</button>
          </div>

          <!-- Curated Tab Content -->
          <div id="main-hub-tab-curated" class="tab-content active" style="padding: 0;">
            <div class="hf-model-grid" id="main-hf-recommended-list">
              <div style="font-size: 0.85rem; color: var(--text-muted); padding: 20px;">Loading recommended models...</div>
            </div>
          </div>

          <!-- Custom Tab Content -->
          <div id="main-hub-tab-custom" class="tab-content" style="padding: 0;">
            <div style="background: rgba(255, 255, 255, 0.03); border: 1px solid var(--card-border); border-radius: 10px; padding: 20px; display: flex; flex-direction: column; gap: 14px;">
              <div style="font-size: 0.95rem; font-weight: 600;">Download any model repository from Hugging Face:</div>
              <div style="display: flex; gap: 10px;">
                <input type="text" id="main-hf-custom-repo-input" placeholder="e.g. mlx-community/Llama-3.2-1B-Instruct-4bit" style="flex: 1; padding: 9px 12px; font-size: 0.85rem;" />
                <button class="btn btn-primary" onclick="downloadMainCustomHfModel()">⬇️ Download</button>
              </div>
              <div style="font-size: 0.82rem; color: var(--text-muted); line-height: 1.6;">
                💡 <strong>Compatibility Tip:</strong> The local runtime natively supports <code>safetensors</code> checkpoints and <code>mlx-quantized</code> 4-bit / 8-bit repositories (e.g. models from <code>mlx-community/*</code>). GGUF binary files are not supported.
              </div>
            </div>
          </div>
        </div>
      </div>
    </main>
  </div>

  <!-- Integration Guide Modal -->
  <div class="modal-overlay" id="integration-modal" onclick="closeIntegrationModal(event)">
    <div class="modal-card" onclick="event.stopPropagation()">
      <div class="modal-header">
        <div class="modal-title">Connect External Apps & CLIs</div>
        <button class="btn-secondary" onclick="closeIntegrationModal()">✕</button>
      </div>

      <div class="tabs">
        <button class="tab-btn active" onclick="switchTab('claude')">Claude Code</button>
        <button class="tab-btn" onclick="switchTab('codex')">Codex CLI</button>
        <button class="tab-btn" onclick="switchTab('continue')">Continue</button>
        <button class="tab-btn" onclick="switchTab('chatgpt')">ChatGPT App / LibreChat</button>
        <button class="tab-btn" onclick="switchTab('python')">Python SDK / cURL</button>
      </div>

      <!-- Claude Code Tab -->
      <div id="tab-claude" class="tab-content active">
        <p>Ensure you have clicked <strong>⚡ Load Model</strong> first, then connect Anthropic's <strong>Claude Code</strong> CLI directly to llmrt:</p>
        <pre><code>export ANTHROPIC_BASE_URL="http://localhost:8000"
export ANTHROPIC_API_KEY="llmrt"
claude</code><button class="copy-code-btn" onclick="copySnippet(this)">Copy</button></pre>
        <p style="font-size: 0.8rem; color: var(--text-muted); margin-top: 8px;">
          llmrt returns recognized model tool requests as Anthropic <code>tool_use</code> blocks. Claude Code runs its own tools and returns results to llmrt; shell and filesystem operations are not run by the server. Tool selection depends on the loaded model following the supplied tool schema and prompt.
        </p>
        <div style="margin-top: 14px; padding: 12px; border-radius: 8px; background: rgba(0,0,0,0.3); border: 1px solid var(--card-border);">
          <div style="display: flex; align-items: center; justify-content: space-between; gap: 10px;">
            <span style="font-size: 0.84rem; font-weight: 600;">Test Loaded Model for Claude Code</span>
            <button class="btn-secondary" style="font-size: 0.78rem; padding: 5px 12px;" onclick="testIntegration('claude')">🔍 Test Connection</button>
          </div>
          <div id="claude-check-result" style="margin-top: 8px; font-size: 0.8rem; display: none;"></div>
        </div>
      </div>

      <!-- Codex CLI Tab -->
      <div id="tab-codex" class="tab-content">
        <p>OpenAI Codex CLI connects to llmrt using the OpenAI <strong>Responses API</strong> protocol (<code>POST /v1/responses</code>) with <code>wire_api = "responses"</code>:</p>
        <pre><code>model = "default"
model_provider = "llmrt"

[model_providers.llmrt]
name = "llmrt"
base_url = "http://localhost:8000/v1"
wire_api = "responses"</code><button class="copy-code-btn" onclick="copySnippet(this)">Copy</button></pre>
        <p style="font-size: 0.8rem; color: var(--text-muted); margin-top: 8px;">
          Add this definition to your user configuration at <code>~/.codex/config.toml</code>.<br>
          <em>Important:</em> Codex requires <code>wire_api = "responses"</code> and rejects Chat Completions endpoints. Codex also ignores provider configurations in project-local config files for security. llmrt provides dedicated <code>/v1/responses</code> streaming and will never silently edit your personal config files.
          When a model requests a function, llmrt returns a Responses API <code>function_call</code>; Codex executes the tool and sends the result back. llmrt does not run shell or filesystem commands.
        </p>
        <div style="margin-top: 14px; padding: 12px; border-radius: 8px; background: rgba(0,0,0,0.3); border: 1px solid var(--card-border);">
          <div style="display: flex; align-items: center; justify-content: space-between; gap: 10px;">
            <span style="font-size: 0.84rem; font-weight: 600;">Test Loaded Model for Codex</span>
            <button class="btn-secondary" style="font-size: 0.78rem; padding: 5px 12px;" onclick="testIntegration('codex')">🔍 Test Connection</button>
          </div>
          <div id="codex-check-result" style="margin-top: 8px; font-size: 0.8rem; display: none;"></div>
        </div>
      </div>

      <!-- Continue Tab -->
      <div id="tab-continue" class="tab-content">
        <p>Configure Continue extension for VS Code / JetBrains in <code>~/.continue/config.json</code>:</p>
        <pre><code>{
  "models": [
    {
      "title": "llmrt (Local Streamed Model)",
      "provider": "openai",
      "model": "default",
      "apiBase": "http://localhost:8000/v1",
      "apiKey": "llmrt"
    }
  ]
}</code><button class="copy-code-btn" onclick="copySnippet(this)">Copy</button></pre>
        <p style="font-size: 0.8rem; color: var(--text-muted); margin-top: 8px;">Continue connects via the OpenAI Chat Completions protocol (<code>/v1/chat/completions</code>).</p>
      </div>

      <!-- ChatGPT Tab -->
      <div id="tab-chatgpt" class="tab-content">
        <p>Point ChatGPT desktop app, OpenWebUI, or LibreChat to your local runtime:</p>
        <div style="background: rgba(0,0,0,0.3); padding: 12px; border-radius: 8px;">
          <div><strong>Base URL:</strong> <code>http://localhost:8000/v1</code></div>
          <div style="margin-top: 6px;"><strong>API Key:</strong> <code>llmrt</code></div>
          <div style="margin-top: 6px;"><strong>Model Name:</strong> <code id="modal-model-name">default</code></div>
        </div>
      </div>

      <!-- Python SDK Tab -->
      <div id="tab-python" class="tab-content">
        <p>Call the OpenAI standard API from Python:</p>
        <pre><code>from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="llmrt")
stream = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Write quicksort in python"}],
    stream=True
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)</code><button class="copy-code-btn" onclick="copySnippet(this)">Copy</button></pre>
      </div>
  <!-- Hugging Face Model Downloader Modal -->
  <div class="modal-overlay" id="hf-modal" onclick="closeHfModal(event)">
    <div class="modal-card" style="max-width: 820px;" onclick="event.stopPropagation()">
      <div class="modal-header">
        <div>
          <div class="modal-title" style="display: flex; align-items: center; gap: 8px;">
            <span>🤗</span> Download from Hugging Face Hub
          </div>
          <div style="font-size: 0.82rem; color: var(--text-muted); margin-top: 2px;">
            Verified 100% compatible models on Apple Silicon (MLX & Safetensors)
          </div>
        </div>
        <button class="btn-secondary" onclick="closeHfModal()">✕</button>
      </div>

      <!-- Live Download Progress Banner -->
      <div id="hf-progress-banner" class="download-progress-container" style="display: none;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
          <div style="font-size: 0.88rem; font-weight: 600; color: #e2e8f0;" id="hf-progress-title">Downloading Model...</div>
          <div style="display: flex; gap: 10px; align-items: center;">
            <span style="font-size: 0.82rem; color: var(--accent); font-weight: 600;" id="hf-progress-stats">0%</span>
            <button class="btn-secondary" style="padding: 2px 8px; font-size: 0.72rem; color: #f87171;" onclick="cancelHfDownload()">Cancel</button>
          </div>
        </div>
        <div class="progress-bar-bg">
          <div class="progress-bar-fill" id="hf-progress-bar"></div>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.76rem; color: var(--text-muted);">
          <span id="hf-progress-file">Preparing...</span>
          <span id="hf-progress-speed">0 MB/s</span>
        </div>
      </div>

      <!-- Download Destination Setting -->
      <div style="background: rgba(255, 255, 255, 0.03); border: 1px solid var(--card-border); border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; display: flex; flex-direction: column; gap: 6px;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
          <label style="font-size: 0.78rem; font-weight: 600; color: #cbd5e1; display: flex; align-items: center; gap: 6px;">
            📁 <span>Custom Download Destination Path:</span>
          </label>
          <button type="button" class="btn-secondary" style="font-size: 0.70rem; padding: 2px 8px; border-radius: 4px;" onclick="resetHfDestPath()">Reset Default</button>
        </div>
        <input type="text" id="hf-dest-path-input" value="~/.lmstudio/models" placeholder="e.g. ~/.lmstudio/models or /Volumes/ExternalSSD/models" style="font-family: monospace; font-size: 0.8rem; padding: 7px 10px; background: rgba(0,0,0,0.3); border: 1px solid var(--card-border); border-radius: 6px; color: #f8fafc; width: 100%; box-sizing: border-box;" />
        <div style="font-size: 0.72rem; color: var(--text-muted);">
          Models will be downloaded into this folder and immediately registered for scanning &amp; execution.
        </div>
      </div>

      <div class="tabs">
        <button class="tab-btn active" id="tab-btn-curated" onclick="switchHfTab('curated')">⭐ Compatible Models (Recommended)</button>
        <button class="tab-btn" id="tab-btn-custom" onclick="switchHfTab('custom')">🔍 Custom Repo ID</button>
      </div>

      <!-- Curated Models Tab -->
      <div id="hf-tab-curated" class="tab-content active">
        <div class="hf-model-grid" id="hf-recommended-list">
          <div style="font-size: 0.85rem; color: var(--text-muted); padding: 20px;">Loading recommended models...</div>
        </div>
      </div>

      <!-- Custom Repo ID Tab -->
      <div id="hf-tab-custom" class="tab-content">
        <div style="background: rgba(255, 255, 255, 0.03); border: 1px solid var(--card-border); border-radius: 10px; padding: 18px; display: flex; flex-direction: column; gap: 12px;">
          <div style="font-size: 0.88rem; font-weight: 600;">Download Any Hugging Face Model:</div>
          <div style="display: flex; gap: 10px;">
            <input type="text" id="hf-custom-repo-input" placeholder="e.g. mlx-community/Llama-3.2-1B-Instruct-4bit" style="flex: 1;" />
            <button class="btn btn-primary" onclick="downloadCustomHfModel()">⬇️ Download</button>
          </div>
          <div style="font-size: 0.78rem; color: var(--text-muted); line-height: 1.5;">
            💡 <strong>Compatibility Tip:</strong> The local runtime natively supports <code>safetensors</code> checkpoints and <code>mlx-quantized</code> 4-bit / 8-bit repositories (e.g. models from <code>mlx-community/*</code>). GGUF binary files are not currently runnable directly.
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    let chatHistory = [];
    let discoveredModels = [];
    let recommendedHfModels = [];
    let selectedModelPath = "";
    let activeLoadedPath = "";
    let isModelLoaded = false;
    let isGenerating = false;
    let shouldAutoScroll = true;
    let hfPollTimer = null;

    // Hugging Face Downloader UI
    function openHfModal() {
      document.getElementById('hf-modal').classList.add('active');
      loadRecommendedHfModels();
      pollHfStatus();
    }

    function switchMainView(viewId) {
      const chatView = document.getElementById('main-view-chat');
      const benchView = document.getElementById('main-view-benchmark');
      const downloadsView = document.getElementById('main-view-downloads');
      const btnChat = document.getElementById('nav-btn-chat');
      const btnBench = document.getElementById('nav-btn-benchmark');
      const btnDownloads = document.getElementById('nav-btn-downloads');

      // Hide all views first
      if (chatView) chatView.style.display = 'none';
      if (benchView) benchView.style.display = 'none';
      if (downloadsView) downloadsView.style.display = 'none';
      if (btnChat) btnChat.classList.remove('active');
      if (btnBench) btnBench.classList.remove('active');
      if (btnDownloads) btnDownloads.classList.remove('active');

      if (viewId === 'downloads') {
        if (downloadsView) downloadsView.style.display = 'flex';
        if (btnDownloads) btnDownloads.classList.add('active');
        loadRecommendedHfModels();
        pollHfStatus();
      } else if (viewId === 'benchmark') {
        if (benchView) benchView.style.display = 'flex';
        if (btnBench) btnBench.classList.add('active');
        updateBenchmarkModelTag();
      } else {
        if (chatView) chatView.style.display = 'flex';
        if (btnChat) btnChat.classList.add('active');
      }
    }

    // Benchmark State & Handlers (Inspired by oMLX)
    let benchmarkHistory = [];

    function updateBenchmarkModelTag() {
      const tag = document.getElementById('bench-active-model-tag');
      if (!tag) return;
      if (activeLoadedPath) {
        const name = activeLoadedPath.split('/').pop();
        tag.innerHTML = `Active Model: <strong>${name}</strong>`;
        tag.style.background = 'rgba(16, 185, 129, 0.15)';
        tag.style.color = '#6ee7b7';
      } else {
        tag.innerHTML = `⚠️ No Model Loaded (Select & load on left)`;
        tag.style.background = 'rgba(239, 68, 68, 0.15)';
        tag.style.color = '#fca5a5';
      }
    }

    function selectBenchmarkPreset(preset) {
      const promptInput = document.getElementById('bench-prompt-input');
      const tokensSlider = document.getElementById('bench-max-tokens');
      const tokensVal = document.getElementById('bench-tokens-val');

      if (preset === 'speed') {
        promptInput.value = 'In 20 words or less, what is gravity and how does it shape planetary orbits?';
        tokensSlider.value = 50;
        tokensVal.innerText = '50';
      } else if (preset === 'coding') {
        promptInput.value = 'Write a fast Python function using binary search to find the peak element in an array of integers. Include docstring and time complexity.';
        tokensSlider.value = 100;
        tokensVal.innerText = '100';
      } else if (preset === 'longqa') {
        promptInput.value = 'Compare and contrast Microservices architecture with Monolithic systems across three core dimensions: latency, deployment complexity, and fault isolation.';
        tokensSlider.value = 250;
        tokensVal.innerText = '250';
      } else if (preset === 'reasoning') {
        promptInput.value = 'Compare and contrast Microservices architecture with Monolithic systems across three core dimensions: latency, deployment complexity, and fault isolation. Provide clear takeaways.';
        tokensSlider.value = 1000;
        tokensVal.innerText = '1000';
      } else if (preset === 'full') {
        promptInput.value = 'Compare and contrast Microservices architecture with Monolithic systems across three core dimensions: latency, deployment complexity, and fault isolation. Provide clear takeaways.';
        tokensSlider.value = 1500;
        tokensVal.innerText = '1500';
      }
    }

    async function runBenchmark() {
      const btn = document.getElementById('bench-run-btn');
      const prompt = document.getElementById('bench-prompt-input').value.trim();
      const maxTokens = parseInt(document.getElementById('bench-max-tokens').value, 10);
      const warmup = document.getElementById('bench-warmup-toggle').checked;

      if (!activeLoadedPath) {
        alert('Please select and load a model from the left sidebar before running a benchmark.');
        return;
      }

      btn.disabled = true;
      btn.innerText = '⏳ Running Benchmark...';

      const outputContainer = document.getElementById('bench-output-container');
      const outputText = document.getElementById('bench-output-text');
      if (outputContainer) outputContainer.style.display = 'block';
      if (outputText) outputText.innerText = 'Generating tokens & measuring Metal GPU throughput...';

      try {
        const skipThinking = document.getElementById('bench-skip-think')?.checked || false;
        const res = await fetch('/api/benchmark/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt, max_tokens: maxTokens, warmup, skip_thinking: skipThinking })
        });
        const data = await res.json();
        if (!res.ok || data.status !== 'ok') {
          throw new Error(data.error?.message || data.error || 'Benchmark failed');
        }

        // Update scorecards
        document.getElementById('bench-stat-ttft').innerHTML = `${data.ttft_ms.toFixed(1)} <span style="font-size: 0.9rem; font-weight: 500;">ms</span>`;
        document.getElementById('bench-stat-prefill').innerHTML = `${data.prefill_tok_s.toFixed(1)} <span style="font-size: 0.9rem; font-weight: 500;">tok/s</span>`;
        document.getElementById('bench-stat-decode').innerHTML = `${data.decode_tok_s.toFixed(1)} <span style="font-size: 0.9rem; font-weight: 500;">tok/s</span>`;
        document.getElementById('bench-stat-mem').innerHTML = `${data.peak_memory_gb.toFixed(2)} <span style="font-size: 0.9rem; font-weight: 500;">GB</span>`;

        if (outputText) {
          const rawOutput = data.sample_output || '';
          if (rawOutput.includes('<think>')) {
            const closedMatch = rawOutput.match(/<think>([\\s\\S]*?)<\\/think>([\\s\\S]*)/i);
            if (closedMatch) {
              const thoughts = closedMatch[1].trim();
              const answer = closedMatch[2].trim();
              outputText.innerHTML = `
                <details class="thought-box">
                  <summary>💭 Thought Process (Click to view)</summary>
                  <div class="thought-content">${escapeHtml(thoughts)}</div>
                </details>
                <div style="margin-top: 6px;">${escapeHtml(answer || '(No answer text generated after thinking)')}</div>
              `;
            } else {
              const openMatch = rawOutput.match(/<think>([\\s\\S]*)/i);
              const thoughts = openMatch ? openMatch[1].trim() : rawOutput;
              outputText.innerHTML = `
                <details class="thought-box" open>
                  <summary>💭 Thinking (hit ${maxTokens} token limit)</summary>
                  <div class="thought-content">${escapeHtml(thoughts)}</div>
                </details>
                <div style="font-size: 0.74rem; color: #c084fc; margin-top: 6px;">
                  💡 Reasoning model reached token limit (${maxTokens} tokens) during its thought scratchpad. Select <strong>Deep Reasoning (1000 tokens)</strong> or <strong>Full Analysis (1500 tokens)</strong> so the model finishes thinking and outputs its answer, or toggle <strong>Skip Thinking</strong> for direct responses.
                </div>
              `;
            }
          } else {
            outputText.innerText = rawOutput || '(Empty output)';
          }
        }

        // Add to history
        benchmarkHistory.unshift({
          model: data.model_name,
          mode: data.mode,
          ttft: `${data.ttft_ms.toFixed(0)} ms`,
          prefill: `${data.prefill_tok_s.toFixed(1)} tok/s`,
          decode: `${data.decode_tok_s.toFixed(1)} tok/s`,
          ram: `${data.peak_memory_gb.toFixed(1)} GB`,
          tokens: `${data.prompt_tokens} in / ${data.completion_tokens} out`,
          time: new Date().toLocaleTimeString()
        });

        renderBenchmarkHistory();
      } catch (err) {
        alert('Benchmark Error: ' + err.message);
        if (outputText) outputText.innerText = '❌ Error: ' + err.message;
      } finally {
        btn.disabled = false;
        btn.innerText = '🚀 Run Benchmark';
      }
    }

    function renderBenchmarkHistory() {
      const tbody = document.getElementById('bench-history-tbody');
      if (!tbody) return;
      if (benchmarkHistory.length === 0) {
        tbody.innerHTML = '<tr><td colspan="8" style="padding: 14px; text-align: center; color: var(--text-muted);">No benchmark runs yet. Click "Run Benchmark" above to test inference speed.</td></tr>';
        return;
      }
      tbody.innerHTML = benchmarkHistory.map(r => `
        <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
          <td style="padding: 8px 6px; font-weight: 600; color: #f8fafc;">${r.model}</td>
          <td style="padding: 8px 6px; color: var(--accent);">${r.mode}</td>
          <td style="padding: 8px 6px; color: #38bdf8; font-weight: 600;">${r.ttft}</td>
          <td style="padding: 8px 6px; color: #a78bfa; font-weight: 600;">${r.prefill}</td>
          <td style="padding: 8px 6px; color: #34d399; font-weight: 600;">${r.decode}</td>
          <td style="padding: 8px 6px; color: #fbbf24;">${r.ram}</td>
          <td style="padding: 8px 6px; color: var(--text-muted);">${r.tokens}</td>
          <td style="padding: 8px 6px; color: var(--text-muted);">${r.time}</td>
        </tr>
      `).join('');
    }

    function clearBenchmarkHistory() {
      benchmarkHistory = [];
      renderBenchmarkHistory();
    }

    // Live Telemetry Poller (3s interval)
    async function pollTelemetry() {
      try {
        const res = await fetch('/api/telemetry');
        if (!res.ok) return;
        const data = await res.json();

        // Update top live pills
        const ramEl = document.getElementById('telem-ram');
        const kvEl = document.getElementById('telem-kv');
        const sysEl = document.getElementById('telem-sys');
        if (ramEl) {
          ramEl.innerText = `⚡ Device: ${data.active_ram_gb.toFixed(1)} / ${data.budget_gb.toFixed(1)} GB`;
        }
        if (kvEl && data.kv_cache) {
          kvEl.innerText = `📦 KV: ${data.kv_cache.resident_mb.toFixed(0)} / ${data.kv_cache.budget_mb.toFixed(0)} MB`;
        }
        if (sysEl) {
          sysEl.innerText = `🖥️ Mac: ${data.system_ram_gb.toFixed(0)} GB`;
        }

        // Update header model status badge
        const statusModelBadge = document.getElementById('status-model-badge');
        const modelDot = document.getElementById('model-dot');
        const modelStatusLabel = document.getElementById('model-status-label');
        if (modelDot && modelStatusLabel) {
          if (data.is_loaded && data.model_name) {
            modelDot.style.background = '#34d399';
            modelStatusLabel.innerText = '● Loaded: ' + data.model_name;
            if (statusModelBadge) {
              statusModelBadge.style.borderColor = 'rgba(52, 211, 153, 0.4)';
              statusModelBadge.style.background = 'rgba(52, 211, 153, 0.12)';
            }
          } else {
            modelDot.style.background = '#94a3b8';
            modelStatusLabel.innerText = '○ Idle / No Model Loaded';
            if (statusModelBadge) {
              statusModelBadge.style.borderColor = 'rgba(148, 163, 184, 0.2)';
              statusModelBadge.style.background = 'rgba(148, 163, 184, 0.08)';
            }
          }
        }

        // Update memory status text in sidebar
        const memStatus = document.getElementById('memory-status-text');
        if (memStatus) {
          if (data.is_loaded && data.model_name) {
            memStatus.innerHTML = `🟢 Ready — ${data.active_ram_gb.toFixed(2)} GB Device RAM in use`;
            memStatus.style.color = '#34d399';
          } else {
            memStatus.innerHTML = `⚪ Idle — 0 MB RAM in use`;
            memStatus.style.color = 'var(--text-muted)';
          }
        }

        // If server auto-unloaded the model
        if (!data.is_loaded && activeLoadedPath) {
          activeLoadedPath = null;
          updateLoadedState(false, null, null);
          updateBenchmarkModelTag();
        }
      } catch (e) {
        // Suppress network polling errors
      }
    }
          updateBenchmarkModelTag();
        }
      } catch (e) {
        // Suppress network polling errors
      }
    }

    function switchHubTab(tabId) {
      document.querySelectorAll('#main-view-downloads .tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('#main-view-downloads .tab-content').forEach(c => c.classList.remove('active'));
      const btn = document.getElementById('main-tab-btn-' + tabId);
      if (btn) btn.classList.add('active');
      const content = document.getElementById('main-hub-tab-' + tabId);
      if (content) content.classList.add('active');
    }

    function syncDestInputs(val) {
      const mainInput = document.getElementById('main-hf-dest-path-input');
      const modalInput = document.getElementById('hf-dest-path-input');
      if (mainInput && mainInput.value !== val) mainInput.value = val;
      if (modalInput && modalInput.value !== val) modalInput.value = val;
    }

    function setBudget(val) {
      const el = document.getElementById('budget-gb');
      if (el) {
        el.value = val;
        updateBudgetVal(val);
      }
    }

    function setKvBudget(val) {
      const el = document.getElementById('kv-budget-mb');
      if (el) {
        el.value = val;
        updateKvVal(val);
      }
    }

    // Hugging Face Downloader UI
    function openHfModal() {
      document.getElementById('hf-modal').classList.add('active');
      loadRecommendedHfModels();
      pollHfStatus();
    }

    function closeHfModal(e) {
      document.getElementById('hf-modal').classList.remove('active');
      if (hfPollTimer) {
        clearInterval(hfPollTimer);
        hfPollTimer = null;
      }
    }

    function switchHfTab(tabId) {
      document.querySelectorAll('#hf-modal .tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('#hf-modal .tab-content').forEach(c => c.classList.remove('active'));
      const btn = document.getElementById('tab-btn-' + tabId);
      if (btn) btn.classList.add('active');
      const content = document.getElementById('hf-tab-' + tabId);
      if (content) content.classList.add('active');
    }

    async function loadRecommendedHfModels() {
      try {
        const res = await fetch('/api/hf/recommended');
        const data = await res.json();
        recommendedHfModels = data.models || [];
        renderRecommendedHfModels();
      } catch (e) {
        console.error("Failed to load recommended models:", e);
      }
    }

    function renderRecommendedHfModels() {
      const containers = [
        document.getElementById('hf-recommended-list'),
        document.getElementById('main-hf-recommended-list'),
      ].filter(Boolean);
      if (containers.length === 0) return;

      containers.forEach(container => {
        container.innerHTML = '';
        recommendedHfModels.forEach(m => {
          const card = document.createElement('div');
          card.className = 'hf-model-card';

          const isInstalled = discoveredModels.some(dm => 
            dm.repo_id === m.repo_id || dm.name === m.name || (dm.path && dm.path.includes(m.repo_id))
          );

          const btnHtml = isInstalled
            ? `<button class="btn-secondary" style="font-size: 0.78rem; padding: 6px 12px; color: #34d399; border-color: rgba(16, 185, 129, 0.4);" disabled>✓ Installed</button>`
            : `<button class="btn btn-primary" style="font-size: 0.78rem; padding: 6px 14px;" onclick="downloadHfModel('${m.repo_id}')">⬇️ Download (${m.size_gb} GB)</button>`;

          card.innerHTML = `
            <div>
              <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 8px;">
                <div style="font-weight: 700; font-size: 0.95rem; color: #f1f5f9;">${m.name}</div>
                <span class="hf-card-badge">${m.badge || m.category}</span>
              </div>
              <div style="font-size: 0.74rem; color: #94a3b8; margin-top: 4px; font-family: monospace;">${m.repo_id}</div>
              <p style="font-size: 0.8rem; color: var(--text-muted); margin-top: 8px; line-height: 1.4;">${m.description}</p>
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 8px; padding-top: 8px; border-top: 1px solid rgba(255, 255, 255, 0.06);">
              <div style="font-size: 0.76rem; color: var(--text-muted);">
                RAM: <strong style="color: var(--accent);">${m.recommended_ram_gb} GB</strong>
              </div>
              ${btnHtml}
            </div>
          `;
          container.appendChild(card);
        });
      });
    }

    function resetHfDestPath() {
      const mainInput = document.getElementById('main-hf-dest-path-input');
      const modalInput = document.getElementById('hf-dest-path-input');
      if (mainInput) mainInput.value = '~/.lmstudio/models';
      if (modalInput) modalInput.value = '~/.lmstudio/models';
    }

    async function downloadCustomHfModel() {
      const input = document.getElementById('hf-custom-repo-input');
      const repoId = input.value.trim();
      if (!repoId) {
        alert("Please enter a Hugging Face repo ID (e.g. mlx-community/Llama-3.2-1B-Instruct-4bit)");
        return;
      }
      downloadHfModel(repoId);
    }

    async function downloadMainCustomHfModel() {
      const input = document.getElementById('main-hf-custom-repo-input');
      const repoId = input ? input.value.trim() : '';
      if (!repoId) {
        alert("Please enter a Hugging Face repo ID (e.g. mlx-community/Llama-3.2-1B-Instruct-4bit)");
        return;
      }
      downloadHfModel(repoId);
    }

    async function downloadHfModel(repoId) {
      try {
        const mainInput = document.getElementById('main-hf-dest-path-input');
        const modalInput = document.getElementById('hf-dest-path-input');
        const customDest = (mainInput && mainInput.value.trim()) || (modalInput && modalInput.value.trim()) || '';

        const banners = [
          document.getElementById('hf-progress-banner'),
          document.getElementById('main-hf-progress-banner'),
        ].filter(Boolean);
        banners.forEach(b => b.style.display = 'flex');

        ['hf-progress-title', 'main-hf-progress-title'].forEach(id => {
          const el = document.getElementById(id);
          if (el) el.innerText = `Downloading ${repoId}...`;
        });
        ['hf-progress-file', 'main-hf-progress-file'].forEach(id => {
          const el = document.getElementById(id);
          if (el) el.innerText = "Connecting to Hugging Face Hub...";
        });
        ['hf-progress-stats', 'main-hf-progress-stats'].forEach(id => {
          const el = document.getElementById(id);
          if (el) el.innerText = "0%";
        });
        ['hf-progress-bar', 'main-hf-progress-bar'].forEach(id => {
          const el = document.getElementById(id);
          if (el) el.style.width = "0%";
        });

        const payload = { repo_id: repoId };
        if (customDest) {
          payload.dest_dir = customDest;
        }

        const res = await fetch('/api/hf/download', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (data.status === 'error') {
          alert("Cannot start download: " + data.message);
          return;
        }

        const destInfo = customDest ? `<br>Destination: <code>${customDest}</code>` : '';
        appendNotice('assistant', `📥 <strong>Started downloading:</strong> <code>${repoId}</code>${destInfo}<br>Progress is tracked in real-time.`);
        pollHfStatus();
      } catch (e) {
        alert("Failed to start download: " + e);
      }
    }

    async function cancelHfDownload() {
      if (!confirm("Are you sure you want to cancel the active download?")) return;
      try {
        await fetch('/api/hf/cancel', { method: 'POST' });
        ['hf-progress-file', 'main-hf-progress-file'].forEach(id => {
          const el = document.getElementById(id);
          if (el) el.innerText = "Download cancelled.";
        });
      } catch (e) {
        console.error("Cancel failed:", e);
      }
    }

    async function pollHfStatus() {
      if (hfPollTimer) clearInterval(hfPollTimer);

      const check = async () => {
        try {
          const res = await fetch('/api/hf/status');
          const data = await res.json();
          const banners = [
            document.getElementById('hf-progress-banner'),
            document.getElementById('main-hf-progress-banner'),
          ].filter(Boolean);

          if (data.status === 'downloading') {
            banners.forEach(b => b.style.display = 'flex');
            ['hf-progress-title', 'main-hf-progress-title'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.innerText = `Downloading ${data.repo_id || 'Model'}...`;
            });
            ['hf-progress-bar', 'main-hf-progress-bar'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.style.width = (data.percent || 0) + '%';
            });
            ['hf-progress-stats', 'main-hf-progress-stats'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.innerText = `${data.percent || 0}% (${data.downloaded_mb || 0} MB / ${data.total_mb || 0} MB)`;
            });
            ['hf-progress-file', 'main-hf-progress-file'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.innerText = data.current_file || 'Downloading tensors...';
            });
            ['hf-progress-speed', 'main-hf-progress-speed'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.innerText = `${data.speed_mb_s || 0} MB/s`;
            });
          } else if (data.status === 'completed') {
            banners.forEach(b => b.style.display = 'flex');
            ['hf-progress-bar', 'main-hf-progress-bar'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.style.width = '100%';
            });
            ['hf-progress-stats', 'main-hf-progress-stats'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.innerText = '100% Completed!';
            });
            ['hf-progress-file', 'main-hf-progress-file'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.innerText = `Saved to ${data.dest_path || 'local storage'}`;
            });
            ['hf-progress-speed', 'main-hf-progress-speed'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.innerText = '';
            });
            clearInterval(hfPollTimer);
            hfPollTimer = null;

            appendNotice('assistant', `🎉 <strong>Download Completed:</strong> <code>${data.repo_id}</code> is ready to use!`);
            loadDiscoveredModels();
            renderRecommendedHfModels();
          } else if (data.status === 'error') {
            banners.forEach(b => b.style.display = 'flex');
            ['hf-progress-stats', 'main-hf-progress-stats'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.innerText = 'Failed';
            });
            ['hf-progress-file', 'main-hf-progress-file'].forEach(id => {
              const el = document.getElementById(id);
              if (el) el.innerText = `Error: ${data.error || 'Unknown error'}`;
            });
            clearInterval(hfPollTimer);
            hfPollTimer = null;
          } else {
            banners.forEach(b => b.style.display = 'none');
            clearInterval(hfPollTimer);
            hfPollTimer = null;
          }
        } catch (e) {
          console.error("Failed to poll download status:", e);
        }
      };

      await check();
      hfPollTimer = setInterval(check, 1000);
    }

    // Sliders
    function updateBudgetVal(val) {
      document.getElementById('budget-gb-val').innerText = parseFloat(val).toFixed(2) + ' GB';
    }
    function updateKvVal(val) {
      const num = parseFloat(val);
      if (num >= 1024) {
        document.getElementById('kv-budget-val').innerText = (num / 1024).toFixed(1) + ' GB';
      } else {
        document.getElementById('kv-budget-val').innerText = num.toFixed(0) + ' MB';
      }
    }
    function updateRepVal(val) {
      document.getElementById('rep-penalty-val').innerText = parseFloat(val).toFixed(2);
    }

    // Modal
    function openIntegrationModal() {
      document.getElementById('integration-modal').classList.add('active');
    }
    function closeIntegrationModal(e) {
      document.getElementById('integration-modal').classList.remove('active');
    }
    function switchTab(tabId) {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
      if (event && event.target) {
        event.target.classList.add('active');
      }
      const targetContent = document.getElementById('tab-' + tabId);
      if (targetContent) targetContent.classList.add('active');
    }
    function copySnippet(btn) {
      const code = btn.parentElement.querySelector('code').innerText;
      navigator.clipboard.writeText(code);
      btn.innerText = 'Copied!';
      setTimeout(() => btn.innerText = 'Copy', 1500);
    }

    let currentSettingsData = null;

    function toggleQuantControls(checked) {
      const box = document.getElementById('quant-controls-box');
      if (box) box.style.display = checked ? 'flex' : 'none';
    }

    function toggleSpecControls(checked) {
      const box = document.getElementById('spec-controls-box');
      if (box) box.style.display = checked ? 'flex' : 'none';
    }

    function applySettingsToInputs(settings) {
      if (!settings) return;
      if (settings.budget_gb !== undefined) {
        setBudget(settings.budget_gb);
      }
      if (settings.kv_budget_mb !== undefined) {
        setKvBudget(settings.kv_budget_mb);
      }
      if (settings.execution_mode) {
        const m = document.getElementById('execution-mode');
        if (m) m.value = settings.execution_mode;
      }
      if (settings.quantize_weights !== undefined) {
        const q = document.getElementById('quantize-toggle');
        if (q) {
          q.checked = !!settings.quantize_weights;
          toggleQuantControls(q.checked);
        }
      }
      if (settings.quant_bits) {
        const qb = document.getElementById('quant-bits-select');
        if (qb) qb.value = String(settings.quant_bits);
      }
      if (settings.quant_group_size) {
        const qg = document.getElementById('quant-group-select');
        if (qg) qg.value = String(settings.quant_group_size);
      }
      if (settings.speculative !== undefined) {
        const s = document.getElementById('speculative-toggle');
        if (s) {
          s.checked = !!settings.speculative;
          toggleSpecControls(s.checked);
        }
      }
      if (settings.speculative_k) {
        const sk = document.getElementById('spec-k-select');
        if (sk) sk.value = String(settings.speculative_k);
      }
      if (settings.repetition_penalty !== undefined) {
        const rp = document.getElementById('rep-penalty');
        if (rp) {
          rp.value = settings.repetition_penalty;
          updateRepVal(settings.repetition_penalty);
        }
      }
      if (settings.pin_model !== undefined) {
        const pin = document.getElementById('pin-model-toggle');
        if (pin) pin.checked = !!settings.pin_model;
      }
      if (settings.idle_ttl_minutes !== undefined) {
        const ttl = document.getElementById('idle-ttl-select');
        if (ttl) ttl.value = String(settings.idle_ttl_minutes);
      }
    }

    async function loadSettings() {
      try {
        const res = await fetch('/api/settings');
        if (!res.ok) return;
        const data = await res.json();
        currentSettingsData = data;

        const sel = document.getElementById('profile-select');
        if (sel && data.profiles) {
          sel.innerHTML = '';
          data.profiles.forEach(p => {
            const opt = document.createElement('option');
            opt.value = p.name;
            opt.innerText = p.description ? `${p.name} — ${p.description.split('—')[0].trim()}` : p.name;
            if (p.name === data.active_profile) opt.selected = true;
            sel.appendChild(opt);
          });
        }

        const badge = document.getElementById('active-profile-badge');
        if (badge) badge.innerText = data.active_profile;

        const activeProf = data.profiles ? data.profiles.find(p => p.name === data.active_profile) : null;
        const descEl = document.getElementById('profile-desc');
        if (descEl && activeProf) {
          descEl.innerText = activeProf.description || 'Custom profile settings';
        }

        if (data.resolved_settings) {
          applySettingsToInputs(data.resolved_settings);
        }
      } catch (e) {
        console.error("Failed to load settings:", e);
      }
    }

    async function switchProfile(name) {
      try {
        const res = await fetch('/api/profiles/switch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name })
        });
        const data = await res.json();
        if (res.ok && data.status === 'ok') {
          await loadSettings();
          if (data.resolved_settings) {
            applySettingsToInputs(data.resolved_settings);
          }
          appendNotice('assistant', `📁 Switched active profile to <strong>${name}</strong>.`);
        } else {
          alert("Failed to switch profile: " + (data.error || 'Unknown error'));
        }
      } catch (e) {
        alert("Error switching profile: " + e);
      }
    }

    async function promptNewProfile() {
      const name = prompt("Enter a unique name for the new profile:");
      if (!name || !name.trim()) return;
      const cleanName = name.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '_');
      const desc = prompt("Enter a short description (optional):", "Custom user profile");

      const defaults = {
        budget_gb: parseFloat(document.getElementById('budget-gb').value),
        kv_budget_mb: parseFloat(document.getElementById('kv-budget-mb').value),
        execution_mode: document.getElementById('execution-mode').value,
        quantize_weights: document.getElementById('quantize-toggle')?.checked || false,
        quant_bits: parseInt(document.getElementById('quant-bits-select')?.value || '4', 10),
        quant_group_size: parseInt(document.getElementById('quant-group-select')?.value || '64', 10),
        speculative: document.getElementById('speculative-toggle')?.checked || false,
        speculative_k: parseInt(document.getElementById('spec-k-select')?.value || '4', 10),
        repetition_penalty: parseFloat(document.getElementById('rep-penalty').value),
        pin_model: document.getElementById('pin-model-toggle')?.checked || false,
        idle_ttl_minutes: parseInt(document.getElementById('idle-ttl-select')?.value || '0', 10)
      };

      try {
        const res = await fetch('/api/profiles/save', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name: cleanName, description: desc || '', defaults })
        });
        const data = await res.json();
        if (res.ok && data.status === 'ok') {
          await switchProfile(cleanName);
        } else {
          alert("Failed to save profile: " + (data.error || 'Unknown error'));
        }
      } catch (e) {
        alert("Error creating profile: " + e);
      }
    }

    async function saveCurrentProfile() {
      const sel = document.getElementById('profile-select');
      const name = sel ? sel.value : 'default';
      const defaults = {
        budget_gb: parseFloat(document.getElementById('budget-gb').value),
        kv_budget_mb: parseFloat(document.getElementById('kv-budget-mb').value),
        execution_mode: document.getElementById('execution-mode').value,
        quantize_weights: document.getElementById('quantize-toggle')?.checked || false,
        quant_bits: parseInt(document.getElementById('quant-bits-select')?.value || '4', 10),
        quant_group_size: parseInt(document.getElementById('quant-group-select')?.value || '64', 10),
        speculative: document.getElementById('speculative-toggle')?.checked || false,
        speculative_k: parseInt(document.getElementById('spec-k-select')?.value || '4', 10),
        repetition_penalty: parseFloat(document.getElementById('rep-penalty').value),
        pin_model: document.getElementById('pin-model-toggle')?.checked || false,
        idle_ttl_minutes: parseInt(document.getElementById('idle-ttl-select')?.value || '0', 10)
      };
      try {
        const res = await fetch('/api/profiles/save', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name, defaults })
        });
        const data = await res.json();
        if (res.ok && data.status === 'ok') {
          alert(`Saved current settings as default for profile '${name}'.`);
          await loadSettings();
        } else {
          alert("Failed to save profile: " + (data.error || 'Unknown error'));
        }
      } catch (e) {
        alert("Error saving profile: " + e);
      }
    }

    async function deleteCurrentProfile() {
      const sel = document.getElementById('profile-select');
      const name = sel ? sel.value : '';
      if (!name) return;
      if (['default', 'low_memory', 'performance'].includes(name)) {
        alert(`Cannot delete built-in protected profile '${name}'.`);
        return;
      }
      if (!confirm(`Delete profile '${name}'? This cannot be undone.`)) return;
      try {
        const res = await fetch('/api/profiles', {
          method: 'DELETE',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name })
        });
        const data = await res.json();
        if (res.ok && data.status === 'ok') {
          await loadSettings();
        } else {
          alert("Failed to delete profile: " + (data.error || 'Unknown error'));
        }
      } catch (e) {
        alert("Error deleting profile: " + e);
      }
    }

    async function testIntegration(clientType) {
      const resultEl = document.getElementById(clientType + '-check-result');
      if (!resultEl) return;
      resultEl.style.display = 'block';
      resultEl.innerHTML = '<span style="color: var(--accent);">⏳ Verifying ' + clientType + ' connection against loaded model...</span>';
      try {
        const res = await fetch('/api/integrations/check', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ type: clientType })
        });
        const data = await res.json();
        if (data.status === 'ok') {
          resultEl.innerHTML = `<span style="color: #34d399; font-weight: 600;">✅ Model check passed.</span> <code>${data.model}</code> generated text in <strong>${data.latency_ms}ms</strong>. This checks model generation, not client tool compatibility.`;
        } else {
          resultEl.innerHTML = `<span style="color: #ef4444; font-weight: 600;">❌ Connection Check Failed:</span> ${data.error || 'Unknown error'}`;
        }
      } catch (e) {
        resultEl.innerHTML = `<span style="color: #ef4444; font-weight: 600;">❌ Network Error:</span> ${e.message}`;
      }
    }

    // Update UI status badges and buttons
    function updateLoadedState(loaded, modelName, budgetGb) {
      isModelLoaded = loaded;
      const badge = document.getElementById('status-badge');
      const badgeText = document.getElementById('active-model-badge');
      const loadBtn = document.getElementById('load-btn');
      const unloadBtn = document.getElementById('unload-btn');
      const memText = document.getElementById('memory-status-text');

      if (loaded) {
        badge.className = 'status-badge loaded';
        badgeText.innerText = 'Ready: ' + (modelName || 'Loaded');
        loadBtn.innerHTML = '⚡ Reload Model';
        unloadBtn.disabled = false;
        memText.innerText = '🟢 Loaded in RAM (' + (budgetGb ? parseFloat(budgetGb).toFixed(1) + ' GB limit' : 'Active') + ')';
        document.getElementById('modal-model-name').innerText = modelName || 'default';
      } else {
        badge.className = 'status-badge unloaded';
        badgeText.innerText = 'No Model Loaded (Idle)';
        loadBtn.innerHTML = '⚡ Load Model';
        unloadBtn.disabled = true;
        memText.innerText = '⚪ Idle — 0 MB RAM in use';
        document.getElementById('modal-model-name').innerText = 'default';
      }
    }

    // Load available models from /api/models
    async function loadDiscoveredModels() {
      try {
        const res = await fetch('/api/models');
        const data = await res.json();
        discoveredModels = data.models || [];
        isModelLoaded = !!data.is_loaded;
        const currentModel = data.current_model || {};

        if (isModelLoaded && currentModel.name) {
          activeLoadedPath = currentModel.path || '';
          updateLoadedState(true, currentModel.name, currentModel.budget_gb);
        } else {
          activeLoadedPath = '';
          updateLoadedState(false, null, 0);
        }

        const listEl = document.getElementById('models-list');
        listEl.innerHTML = '';

        if (discoveredModels.length === 0) {
          listEl.innerHTML = '<div style="font-size: 0.8rem; color: var(--text-muted);">No local models found in ~/.lmstudio or ~/.cache.</div>';
          return;
        }

        // Set default selection if none
        if (!selectedModelPath && discoveredModels.length > 0) {
          selectedModelPath = activeLoadedPath || discoveredModels[0].path;
        }

        discoveredModels.forEach(m => {
          const card = document.createElement('div');
          const isSelected = m.path === selectedModelPath;
          const isResident = isModelLoaded && m.path === activeLoadedPath;

          card.className = 'model-card' + (isSelected ? ' active' : '') + (isResident ? ' is-resident' : '');
          card.onclick = () => selectModel(m.path, card);

          const moeTag = m.is_moe ? '<span class="meta-tag moe">MoE</span>' : '';
          const ssmTag = m.has_linear_attn ? '<span class="meta-tag ssm">⚡ Hybrid SSM</span>' : '';
          const residentTag = isResident ? '<span class="meta-tag resident">🟢 Active in RAM</span>' : '';
          const unsupportedTag = (m.is_supported === false)
            ? `<span class="meta-tag unsupported" title="${m.unsupported_reason || ''}">⚠️ ${m.format === 'gguf' ? 'GGUF (Unsupported)' : 'Unsupported'}</span>`
            : '';

          card.innerHTML = `
            <div class="model-card-header">
              <div class="model-title">${m.name}</div>
            </div>
            <div class="model-meta">
              <span class="meta-tag">${m.size_gb} GB</span>
              <span class="meta-tag">${m.format}</span>
              ${moeTag}
              ${ssmTag}
              ${unsupportedTag}
              ${residentTag}
            </div>
          `;
          listEl.appendChild(card);
        });
      } catch (e) {
        console.error("Failed to load models:", e);
      }
    }

    function selectModel(path, cardEl) {
      selectedModelPath = path;
      document.querySelectorAll('.model-card').forEach(c => c.classList.remove('active'));
      cardEl.classList.add('active');

      const mName = (discoveredModels.find(m => m.path === path)?.name) || path.split('/').pop() || 'default';
      const codexPre = document.querySelector('#tab-codex pre code');
      if (codexPre) {
        codexPre.innerText = `model = "${mName}"\nmodel_provider = "llmrt"\n\n[model_providers.llmrt]\nname = "llmrt"\nbase_url = "http://localhost:8000/v1"\nwire_api = "responses"`;
      }
      const continuePre = document.querySelector('#tab-continue pre code');
      if (continuePre) {
        continuePre.innerText = JSON.stringify({
          models: [{
            title: `llmrt (${mName})`,
            provider: "openai",
            model: mName,
            apiBase: "http://localhost:8000/v1",
            apiKey: "llmrt"
          }]
        }, null, 2);
      }

      if (currentSettingsData && currentSettingsData.per_model_settings) {
        const pName = path.split('/').pop();
        const custom = currentSettingsData.per_model_settings[pName] || currentSettingsData.per_model_settings[path];
        if (custom) {
          applySettingsToInputs(custom);
        } else if (currentSettingsData.active_profile_defaults) {
          applySettingsToInputs(currentSettingsData.active_profile_defaults);
        }
      }
    }

    // Load Model into RAM
    async function loadModel() {
      if (!selectedModelPath) {
        alert("Please select a model from the list first.");
        return;
      }
      const selectedModel = discoveredModels.find(m => m.path === selectedModelPath);
      if (selectedModel && selectedModel.is_supported === false) {
        alert(`Cannot load ${selectedModel.name}:\\n\\n${selectedModel.unsupported_reason}`);
        appendNotice('assistant', `⚠️ <strong>Cannot Load ${selectedModel.name}:</strong><br>${selectedModel.unsupported_reason}`);
        return;
      }

      const loadBtn = document.getElementById('load-btn');
      const unloadBtn = document.getElementById('unload-btn');
      const originalText = loadBtn.innerHTML;

      loadBtn.innerHTML = '⏳ Loading Model into RAM...';
      loadBtn.disabled = true;
      unloadBtn.disabled = true;

      const budgetGb = parseFloat(document.getElementById('budget-gb').value);
      const payload = {
        model_path: selectedModelPath,
        budget_gb: budgetGb,
        kv_budget_mb: parseFloat(document.getElementById('kv-budget-mb').value),
        mode: document.getElementById('execution-mode').value,
        quantize_weights: document.getElementById('quantize-toggle')?.checked || false,
        quant_bits: parseInt(document.getElementById('quant-bits-select')?.value || '4', 10),
        quant_group_size: parseInt(document.getElementById('quant-group-select')?.value || '64', 10),
        speculative: document.getElementById('speculative-toggle')?.checked || false,
        speculative_k: parseInt(document.getElementById('spec-k-select')?.value || '4', 10),
        repetition_penalty: parseFloat(document.getElementById('rep-penalty').value),
        pin_model: document.getElementById('pin-model-toggle')?.checked || false,
        idle_ttl_minutes: parseInt(document.getElementById('idle-ttl-select')?.value || '0', 10),
        save_settings: document.getElementById('save-model-settings-toggle')?.checked ?? true,
      };

      try {
        const res = await fetch('/api/models/load', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (res.ok && data.status === 'ok') {
          loadBtn.innerHTML = '✅ Model Loaded!';
          activeLoadedPath = selectedModelPath;
          updateLoadedState(true, data.model, budgetGb);
          updateBenchmarkModelTag();
          pollTelemetry();

          appendNotice('assistant', `✅ <strong>${data.model}</strong> loaded successfully with ${budgetGb.toFixed(1)} GB device memory limit. You can now chat, run benchmarks, or connect a client that uses the supported tool-call APIs.`);
          setTimeout(() => {
            loadBtn.disabled = false;
            updateLoadedState(true, data.model, budgetGb);
            loadDiscoveredModels();
          }, 1200);
        } else {
          const errText = (data && data.error && data.error.message) || data.message || 'Unknown error occurred while loading';
          alert('Error loading model:\\n\\n' + errText);
          appendNotice('assistant', `❌ <strong>Load Failed:</strong> ${errText}`);
          loadBtn.innerHTML = originalText;
          loadBtn.disabled = false;
          unloadBtn.disabled = !isModelLoaded;
        }
      } catch (e) {
        alert('Network error loading model: ' + e);
        loadBtn.innerHTML = originalText;
        loadBtn.disabled = false;
        unloadBtn.disabled = !isModelLoaded;
      }
    }

      try {
        const res = await fetch('/api/models/load', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (res.ok && data.status === 'ok') {
          loadBtn.innerHTML = '✅ Model Loaded!';
          activeLoadedPath = selectedModelPath;
          updateLoadedState(true, data.model, budgetGb);
          updateBenchmarkModelTag();
          pollTelemetry();

          appendNotice('assistant', `✅ <strong>${data.model}</strong> loaded successfully with ${budgetGb.toFixed(1)} GB RAM limit. You can now chat or run benchmarks!`);
          setTimeout(() => {
            loadBtn.disabled = false;
            updateLoadedState(true, data.model, budgetGb);
            loadDiscoveredModels();
          }, 1200);
        } else {
          const errText = (data && data.error && data.error.message) || data.message || 'Unknown error occurred while loading';
          alert('Error loading model:\\n\\n' + errText);
          appendNotice('assistant', `❌ <strong>Load Failed:</strong> ${errText}`);
          loadBtn.innerHTML = originalText;
          loadBtn.disabled = false;
          unloadBtn.disabled = !isModelLoaded;
        }
      } catch (e) {
        alert('Network error loading model: ' + e);
        loadBtn.innerHTML = originalText;
        loadBtn.disabled = false;
        unloadBtn.disabled = !isModelLoaded;
      }
    }

    // Unload Model to completely free RAM
    async function unloadModel() {
      if (!isModelLoaded) return;
      const loadBtn = document.getElementById('load-btn');
      const unloadBtn = document.getElementById('unload-btn');

      unloadBtn.innerHTML = '⏳ Freeing RAM...';
      unloadBtn.disabled = true;
      loadBtn.disabled = true;

      try {
        const res = await fetch('/api/models/unload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' }
        });
        const data = await res.json();
        if (data.status === 'ok') {
          activeLoadedPath = '';
          updateLoadedState(false, null, 0);
          updateBenchmarkModelTag();
          pollTelemetry();
          appendNotice('assistant', '⏹ <strong>Model unloaded.</strong> Unified memory and GPU cache have been completely freed (0 MB RAM).');
          loadDiscoveredModels();
        } else {
          alert('Error unloading model: ' + (data.error || 'Unknown error'));
          unloadBtn.disabled = false;
        }
      } catch (e) {
        alert('Network error unloading model: ' + e);
        unloadBtn.disabled = false;
      } finally {
        loadBtn.disabled = false;
        unloadBtn.innerHTML = '⏹ Unload Model (Free RAM)';
      }
    }

    // Auto resize input textarea
    function autoResize(el) {
      el.style.height = 'auto';
      el.style.height = Math.min(el.scrollHeight, 160) + 'px';
    }

    function handleKeyDown(e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    }

    function resetChat() {
      chatHistory = [];
      const messagesEl = document.getElementById('chat-messages');
      messagesEl.innerHTML = `
        <div class="message assistant">
          <div class="bubble">
            Chat history cleared. Send a prompt to begin a new session.
          </div>
        </div>
      `;
      scrollToBottom(true);
    }

    function appendNotice(role, htmlContent) {
      const messagesEl = document.getElementById('chat-messages');
      const msgDiv = document.createElement('div');
      msgDiv.className = 'message ' + role;

      const bubbleDiv = document.createElement('div');
      bubbleDiv.className = 'bubble notice-box';
      bubbleDiv.innerHTML = htmlContent;

      msgDiv.appendChild(bubbleDiv);
      messagesEl.appendChild(msgDiv);
      scrollToBottom(true);
      return bubbleDiv;
    }

    // Setup scroll tracking so auto-scroll doesn't fight the user
    function setupScrollTracking() {
      const el = document.getElementById('chat-messages');
      el.addEventListener('scroll', () => {
        const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
        shouldAutoScroll = distFromBottom < 80;
      });
    }

    function scrollToBottom(force = false) {
      const el = document.getElementById('chat-messages');
      if (!el) return;
      if (force || shouldAutoScroll) {
        el.scrollTop = el.scrollHeight;
      }
    }

    // Send chat message
    async function sendMessage() {
      if (isGenerating) return;

      // Guard: Make sure a model is loaded before sending!
      if (!isModelLoaded) {
        appendNotice('assistant', '⚠️ <strong>No model is loaded in memory.</strong><br>Please select a model from the list and click <strong style="color: #34d399;">⚡ Load Model</strong> first.');
        return;
      }

      const input = document.getElementById('chat-input');
      const text = input.value.trim();
      if (!text) return;

      input.value = '';
      autoResize(input);

      // Append user bubble
      appendMessage('user', text);
      chatHistory.push({ role: 'user', content: text });

      // Create assistant container
      const assistantBubble = appendMessage('assistant', '');
      isGenerating = true;
      shouldAutoScroll = true;
      document.getElementById('send-btn').innerText = '...';

      let accumulated = '';
      let renderScheduled = false;
      const t0 = performance.now();

      function scheduleUpdate() {
        if (!renderScheduled) {
          renderScheduled = true;
          requestAnimationFrame(() => {
            assistantBubble.innerHTML = formatMarkdown(accumulated);
            scrollToBottom();
            renderScheduled = false;
          });
        }
      }

      const thinkingToggle = document.getElementById('chat-thinking-toggle');
      const skipThinking = thinkingToggle ? !thinkingToggle.checked : false;
      const maxTokens = parseInt(document.getElementById('chat-max-tokens')?.value || '1024');

      try {
        const res = await fetch('/v1/chat/completions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            messages: chatHistory,
            stream: true,
            max_tokens: maxTokens,
            skip_thinking: skipThinking,
            repetition_penalty: parseFloat(document.getElementById('rep-penalty').value)
          })
        });

        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          assistantBubble.innerHTML = `<span style="color: #f87171;">⚠️ ${errData.error?.message || 'Server error (' + res.status + ')'}</span>`;
          if (res.status === 400 && errData.error?.message?.includes("No model is currently loaded")) {
            updateLoadedState(false, null, 0);
          }
          return;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let sseBuffer = '';

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          sseBuffer += decoder.decode(value, { stream: true });
          const lines = sseBuffer.split('\\n');
          // Retain the trailing incomplete line in the buffer
          sseBuffer = lines.pop() || '';

          for (const line of lines) {
            const trimmed = line.trim();
            if (trimmed.startsWith('data: ')) {
              const dataStr = trimmed.slice(6).trim();
              if (dataStr === '[DONE]') break;
              try {
                const parsed = JSON.parse(dataStr);
                const delta = parsed.choices?.[0]?.delta?.content || '';
                accumulated += delta;
                scheduleUpdate();
              } catch (err) {}
            }
          }
        }

        if (sseBuffer.trim().startsWith('data: ')) {
          const dataStr = sseBuffer.trim().slice(6).trim();
          if (dataStr !== '[DONE]') {
            try {
              const parsed = JSON.parse(dataStr);
              accumulated += parsed.choices?.[0]?.delta?.content || '';
            } catch (err) {}
          }
        }

        // Final atomic render on completion
        assistantBubble.innerHTML = formatMarkdown(accumulated, true);
        scrollToBottom(true);

        const elapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
        chatHistory.push({ role: 'assistant', content: accumulated });

        // Add telemetry pill
        const telemDiv = document.createElement('div');
        telemDiv.className = 'telemetry-bar';
        telemDiv.innerHTML = `<span class="telemetry-pill">⏱ ${elapsedSec}s</span><span class="telemetry-pill">Model: ${document.getElementById('active-model-badge').innerText.replace('Ready: ', '')}</span>`;
        assistantBubble.parentElement.appendChild(telemDiv);

      } catch (err) {
        assistantBubble.innerHTML = '<span style="color: #ef4444;">Error communicating with local server: ' + err + '</span>';
      } finally {
        isGenerating = false;
        document.getElementById('send-btn').innerText = 'Send';
        scrollToBottom(true);
      }
    }

    function appendMessage(role, content) {
      const messagesEl = document.getElementById('chat-messages');
      const msgDiv = document.createElement('div');
      msgDiv.className = 'message ' + role;

      const bubbleDiv = document.createElement('div');
      bubbleDiv.className = 'bubble';
      bubbleDiv.innerHTML = formatMarkdown(content, true);

      msgDiv.appendChild(bubbleDiv);
      messagesEl.appendChild(msgDiv);
      scrollToBottom(true);
      return bubbleDiv;
    }

    // Markdown Formatter (Headers, bold, code blocks, lists)
    function escapeHtml(str) {
      if (!str) return '';
      return str
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    }

    function renderMarkdownBody(str) {
      if (!str) return '';
      let html = escapeHtml(str);

      // Code blocks ```lang ... ```
      html = html.replace(/```([a-zA-Z0-9_-]*)\\n([\\s\\S]*?)```/g, (match, lang, code) => {
        return `<pre><button class="copy-code-btn" onclick="copySnippet(this)">Copy</button><code>${code.trim()}</code></pre>`;
      });

      // Inline code
      html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

      // Bold & Italic
      html = html.replace(/\\*\\*([^\\*]+)\\*\\*/g, '<strong>$1</strong>');
      html = html.replace(/\\*([^\\*]+)\\*/g, '<em>$1</em>');

      // Paragraph newlines
      html = html.replace(/\\n/g, '<br>');
      return html;
    }

    function formatMarkdown(text, isDone = false) {
      if (!text) return '';

      // Check for <think> reasoning tags
      const hasClosedThink = /<think>([\\s\\S]*?)<\\/think>/i.test(text);
      const hasUnclosedThink = /<think>([\\s\\S]*)$/i.test(text);

      if (hasClosedThink) {
        return text.replace(/<think>([\\s\\S]*?)<\\/think>/gi, (match, thoughts) => {
          const cleanThoughts = escapeHtml(thoughts.trim());
          return `<details class="thought-box"><summary>💭 Thought Process (Click to expand)</summary><div class="thought-content">${cleanThoughts}</div></details>`;
        }).replace(/([\\s\\S]*)/, (m) => {
          const parts = m.split(/(<details[\\s\\S]*?<\\/details>)/g);
          return parts.map(p => p.startsWith('<details') ? p : renderMarkdownBody(p)).join('');
        });
      } else if (hasUnclosedThink) {
        if (isDone) {
          return text.replace(/<think>([\\s\\S]*)$/gi, (match, thoughts) => {
            const cleanThoughts = escapeHtml(thoughts.trim());
            return `<details class="thought-box" open><summary>💭 Thought Process (Token limit reached)</summary><div class="thought-content">${cleanThoughts}</div></details>
            <div style="margin-top: 10px; padding: 10px 14px; background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.3); border-radius: 8px; font-size: 0.8rem; color: #fbbf24;">
              ⚠️ <strong>Token limit reached during model reasoning.</strong> The model was still thinking before formulating its answer. Select <strong>2048</strong> or <strong>4096 Max Tokens</strong> above, or uncheck <strong>🧠 Thinking Mode</strong> for direct responses.
            </div>`;
          });
        }
        return text.replace(/<think>([\\s\\S]*)$/gi, (match, thoughts) => {
          const cleanThoughts = escapeHtml(thoughts.trim());
          return `<details class="thought-box" open><summary><span class="thinking-dot"></span> 💭 Thinking...</summary><div class="thought-content">${cleanThoughts}</div></details>`;
        });
      }

      return renderMarkdownBody(text);
    }

    // Init on load
    window.addEventListener('DOMContentLoaded', () => {
      setupScrollTracking();
      loadSettings();
      loadDiscoveredModels();
      pollTelemetry();
      setInterval(pollTelemetry, 3000);
    });
  </script>
</body>
</html>
"""
    return html.replace("__MAX_RAM_GB__", f"{max_ram_gb:.1f}").replace("__MAX_RAM_INT__", str(max_ram_int))
