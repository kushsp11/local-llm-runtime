"""Web UI Dashboard and Interactive Chat Interface for local-llm-runtime.

Self-contained, production-grade Single-Page Application (SPA) served directly
by the local server without external npm or node runtime dependencies.
"""
from __future__ import annotations


def get_web_ui_html() -> str:
    """Generate the self-contained HTML/CSS/JS string for the llmrt Web UI."""
    return """<!DOCTYPE html>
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

    <div class="header-actions">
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
            <span style="font-size: 0.72rem; cursor: pointer; color: var(--accent); text-transform: none; font-weight: 500;" onclick="loadDiscoveredModels()">↻ Rescan</span>
          </div>
          <div id="models-list">
            <div style="font-size: 0.8rem; color: var(--text-muted);">Scanning local storage...</div>
          </div>
        </div>

        <!-- Section 2: Memory & Generation Controls (Simplified Terms) -->
        <div style="display: flex; flex-direction: column; gap: 10px;">
          <div class="sidebar-section-title">2. Memory & Speed Settings</div>

          <!-- Unified Memory Limit -->
          <div class="control-group">
            <div class="control-label">
              <span>RAM Limit (Unified Memory)</span>
              <span class="control-val" id="budget-gb-val">2.00 GB</span>
            </div>
            <div class="control-help">Caps RAM usage so your Mac stays fast and never runs out of memory.</div>
            <input type="range" id="budget-gb" min="0.5" max="16.0" step="0.25" value="2.00" oninput="updateBudgetVal(this.value)">
          </div>

          <!-- Chat History Context Memory -->
          <div class="control-group">
            <div class="control-label">
              <span>Chat History Memory</span>
              <span class="control-val" id="kv-budget-val">4.0 MB</span>
            </div>
            <div class="control-help">Memory allocated for remembering long conversation context.</div>
            <input type="range" id="kv-budget-mb" min="1.0" max="64.0" step="1.0" value="4.0" oninput="updateKvVal(this.value)">
          </div>

          <!-- Word Variety -->
          <div class="control-group">
            <div class="control-label">
              <span>Word Variety (Anti-Repetition)</span>
              <span class="control-val" id="rep-penalty-val">1.15</span>
            </div>
            <div class="control-help">Prevents the model from repeating words or phrases (1.15 recommended).</div>
            <input type="range" id="rep-penalty" min="1.0" max="1.4" step="0.05" value="1.15" oninput="updateRepVal(this.value)">
          </div>

          <!-- Performance Profile -->
          <div class="control-group">
            <div class="control-label">
              <span>Performance Profile</span>
            </div>
            <div class="control-help">Weight loading strategy for Apple Silicon GPU:</div>
            <select id="execution-mode">
              <option value="adaptive" selected>Adaptive (Fast & Balanced — Recommended)</option>
              <option value="pipelined">Pipelined (Double-Buffered GPU Streaming)</option>
              <option value="segmented">Segmented (Strict Low-RAM Budget)</option>
            </select>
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

    <!-- Chat View -->
    <main>
      <div class="chat-messages" id="chat-messages">
        <div class="message assistant">
          <div class="bubble">
            <strong>Welcome to local-llm-runtime.</strong><br><br>
            To keep your Mac fast and save memory, no models run in the background automatically.<br><br>
            <strong>To begin:</strong><br>
            1. Select a model from the list on the left.<br>
            2. Adjust your <strong>RAM Limit</strong> if needed.<br>
            3. Click <strong style="color: #34d399;">⚡ Load Model</strong> to load it into memory and chat!
          </div>
        </div>
      </div>

      <!-- Input Bar -->
      <div class="chat-input-bar">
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
        <button class="tab-btn" onclick="switchTab('codex')">Codex / Continue</button>
        <button class="tab-btn" onclick="switchTab('chatgpt')">ChatGPT App / LibreChat</button>
        <button class="tab-btn" onclick="switchTab('python')">Python SDK / cURL</button>
      </div>

      <!-- Claude Code Tab -->
      <div id="tab-claude" class="tab-content active">
        <p>Ensure you have clicked <strong>⚡ Load Model</strong> first, then use your local memory-budgeted model with Anthropic's <strong>Claude Code</strong> CLI:</p>
        <pre><code>export ANTHROPIC_BASE_URL="http://localhost:8000"
export ANTHROPIC_API_KEY="llmrt"
claude</code><button class="copy-code-btn" onclick="copySnippet(this)">Copy</button></pre>
        <p style="font-size: 0.8rem; color: var(--text-muted);">llmrt implements native <code>/v1/messages</code> streaming to handle Claude Code prompts directly.</p>
      </div>

      <!-- Codex / Continue Tab -->
      <div id="tab-codex" class="tab-content">
        <p>Add this model definition to your <code>~/.continue/config.json</code> or Codex setup:</p>
        <pre><code>{
  "models": [
    {
      "title": "llmrt (Local 30B MoE)",
      "provider": "openai",
      "model": "default",
      "apiBase": "http://localhost:8000/v1",
      "apiKey": "llmrt"
    }
  ]
}</code><button class="copy-code-btn" onclick="copySnippet(this)">Copy</button></pre>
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
    </div>
  </div>

  <script>
    let chatHistory = [];
    let discoveredModels = [];
    let selectedModelPath = "";
    let activeLoadedPath = "";
    let isModelLoaded = false;
    let isGenerating = false;
    let shouldAutoScroll = true;

    // Sliders
    function updateBudgetVal(val) {
      document.getElementById('budget-gb-val').innerText = parseFloat(val).toFixed(2) + ' GB';
    }
    function updateKvVal(val) {
      document.getElementById('kv-budget-val').innerText = parseFloat(val).toFixed(1) + ' MB';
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
      event.target.classList.add('active');
      document.getElementById('tab-' + tabId).classList.add('active');
    }
    function copySnippet(btn) {
      const code = btn.parentElement.querySelector('code').innerText;
      navigator.clipboard.writeText(code);
      btn.innerText = 'Copied!';
      setTimeout(() => btn.innerText = 'Copy', 1500);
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
          const residentTag = isResident ? '<span class="meta-tag resident">🟢 Active in RAM</span>' : '';
          const unsupportedTag = (m.is_supported === false)
            ? `<span class="meta-tag unsupported" title="${m.unsupported_reason || ''}">⚠️ ${m.format === 'gguf' ? 'GGUF' : 'Hybrid Linear Attn'} (Unsupported)</span>`
            : '';

          card.innerHTML = `
            <div class="model-card-header">
              <div class="model-title">${m.name}</div>
            </div>
            <div class="model-meta">
              <span class="meta-tag">${m.size_gb} GB</span>
              <span class="meta-tag">${m.format}</span>
              ${moeTag}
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
        repetition_penalty: parseFloat(document.getElementById('rep-penalty').value),
        mode: document.getElementById('execution-mode').value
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

          appendNotice('assistant', `✅ <strong>${data.model}</strong> loaded successfully with ${budgetGb.toFixed(1)} GB RAM limit. You can now chat or use external tools!`);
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

      try {
        const res = await fetch('/v1/chat/completions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            messages: chatHistory,
            stream: true,
            max_tokens: 512,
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

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          const textChunk = decoder.decode(value, { stream: true });
          const lines = textChunk.split('\\n');

          for (const line of lines) {
            if (line.startsWith('data: ')) {
              const dataStr = line.slice(6).trim();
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

        // Final atomic render on completion
        assistantBubble.innerHTML = formatMarkdown(accumulated);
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
      bubbleDiv.innerHTML = formatMarkdown(content);

      msgDiv.appendChild(bubbleDiv);
      messagesEl.appendChild(msgDiv);
      scrollToBottom(true);
      return bubbleDiv;
    }

    // Markdown Formatter (Headers, bold, code blocks, lists)
    function formatMarkdown(text) {
      if (!text) return '';
      let html = text
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');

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

    // Init on load
    window.addEventListener('DOMContentLoaded', () => {
      setupScrollTracking();
      loadDiscoveredModels();
    });
  </script>
</body>
</html>
"""
