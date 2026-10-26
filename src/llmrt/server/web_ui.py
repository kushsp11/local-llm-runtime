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
      --warning: #f59e0b;
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --code-bg: #030712;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: var(--font-sans);
      background: radial-gradient(circle at 15% 15%, #131b2e 0%, var(--bg) 100%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    /* Header */
    header {
      height: 60px;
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
      gap: 6px;
      padding: 4px 10px;
      border-radius: 9999px;
      background: rgba(16, 185, 129, 0.1);
      border: 1px solid rgba(16, 185, 129, 0.2);
      font-size: 0.75rem;
      color: #34d399;
      font-weight: 500;
    }

    .status-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #10b981;
      box-shadow: 0 0 8px #10b981;
      animation: pulse 2s infinite;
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
    .btn-primary:hover {
      background: linear-gradient(135deg, var(--primary-hover), var(--primary));
      transform: translateY(-1px);
    }

    /* Main Container */
    .app-body {
      display: flex;
      flex: 1;
      height: calc(100vh - 60px);
      overflow: hidden;
    }

    /* Sidebar / Settings Drawer */
    aside {
      width: 380px;
      border-right: 1px solid var(--card-border);
      background: rgba(15, 21, 37, 0.6);
      backdrop-filter: blur(12px);
      display: flex;
      flex-direction: column;
      overflow-y: auto;
      padding: 20px;
      gap: 20px;
    }

    .sidebar-section-title {
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--accent);
      font-weight: 700;
      margin-bottom: 8px;
    }

    .control-group {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .control-label {
      font-size: 0.85rem;
      color: var(--text-muted);
      display: flex;
      justify-content: space-between;
    }
    .control-val {
      color: var(--text);
      font-weight: 600;
      font-family: var(--font-mono);
    }

    select, input[type="text"] {
      width: 100%;
      background: rgba(0, 0, 0, 0.35);
      border: 1px solid var(--card-border);
      border-radius: 8px;
      color: var(--text);
      padding: 9px 12px;
      font-size: 0.88rem;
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
      background: rgba(255, 255, 255, 0.1);
      border-radius: 3px;
      outline: none;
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

    .model-card {
      padding: 10px 12px;
      background: rgba(0, 0, 0, 0.25);
      border: 1px solid var(--card-border);
      border-radius: 8px;
      cursor: pointer;
      transition: all 0.15s ease;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .model-card:hover {
      border-color: var(--card-border-hover);
      background: rgba(99, 102, 241, 0.05);
    }
    .model-card.active {
      border-color: var(--primary);
      background: rgba(99, 102, 241, 0.12);
    }

    .model-title {
      font-size: 0.88rem;
      font-weight: 600;
      color: var(--text);
      word-break: break-all;
    }
    .model-meta {
      font-size: 0.75rem;
      color: var(--text-muted);
      display: flex;
      gap: 8px;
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
    }

    /* Main Chat Section */
    main {
      flex: 1;
      display: flex;
      flex-direction: column;
      height: 100%;
      position: relative;
    }

    .chat-messages {
      flex: 1;
      overflow-y: auto;
      padding: 24px 32px;
      display: flex;
      flex-direction: column;
      gap: 20px;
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

    .telemetry-bar {
      font-size: 0.75rem;
      color: var(--text-muted);
      display: flex;
      align-items: center;
      gap: 12px;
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
      padding: 16px 32px 24px;
      background: rgba(9, 13, 22, 0.8);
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
      <div class="status-badge">
        <div class="status-dot"></div>
        <span id="active-model-badge">Loading model...</span>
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
      <div>
        <div class="sidebar-section-title">Hardware & Memory Budget</div>
        <div class="control-group" style="margin-top: 10px;">
          <div class="control-label">
            <span>Device Budget</span>
            <span class="control-val" id="budget-gb-val">2.00 GB</span>
          </div>
          <input type="range" id="budget-gb" min="0.5" max="16.0" step="0.25" value="2.00" oninput="updateBudgetVal(this.value)">
        </div>

        <div class="control-group" style="margin-top: 14px;">
          <div class="control-label">
            <span>KV Cache Budget</span>
            <span class="control-val" id="kv-budget-val">4.0 MB</span>
          </div>
          <input type="range" id="kv-budget-mb" min="1.0" max="64.0" step="1.0" value="4.0" oninput="updateKvVal(this.value)">
        </div>

        <div class="control-group" style="margin-top: 14px;">
          <div class="control-label">
            <span>Repetition Penalty</span>
            <span class="control-val" id="rep-penalty-val">1.15</span>
          </div>
          <input type="range" id="rep-penalty" min="1.0" max="1.4" step="0.05" value="1.15" oninput="updateRepVal(this.value)">
        </div>

        <div class="control-group" style="margin-top: 14px;">
          <label class="control-label">Execution Mode</label>
          <select id="execution-mode">
            <option value="adaptive" selected>adaptive (Double-Buffered Pipelining)</option>
            <option value="pipelined">pipelined</option>
            <option value="segmented">segmented</option>
          </select>
        </div>
      </div>

      <div style="margin-top: 10px;">
        <div class="sidebar-section-title" style="display: flex; justify-content: space-between;">
          <span>Available Local Models</span>
          <span style="font-size: 0.7rem; cursor: pointer; color: var(--text-muted);" onclick="loadDiscoveredModels()">↻ Rescan</span>
        </div>
        <div id="models-list" style="display: flex; flex-direction: column; gap: 8px; margin-top: 10px;">
          <div style="font-size: 0.8rem; color: var(--text-muted);">Scanning local storage...</div>
        </div>
      </div>

      <button id="apply-btn" class="btn-primary" style="margin-top: auto;" onclick="applyConfiguration()">
        Apply & Reload Model
      </button>
    </aside>

    <!-- Chat View -->
    <main>
      <div class="chat-messages" id="chat-messages">
        <div class="message assistant">
          <div class="bubble">
            <strong>Welcome to local-llm-runtime.</strong><br>
            Your Apple Silicon Unified Memory runtime is active. You can chat here directly, switch models in the sidebar, or connect <strong>Claude Code</strong>, <strong>Codex</strong>, or the <strong>ChatGPT app</strong> via the OpenAI/Anthropic-compatible server.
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
        <p>Use your local memory-budgeted models with Anthropic's <strong>Claude Code</strong> CLI natively:</p>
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
    let isGenerating = false;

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

    // Load available models from /api/models
    async function loadDiscoveredModels() {
      try {
        const res = await fetch('/api/models');
        const data = await res.json();
        discoveredModels = data.models || [];
        const currentModel = data.current_model || {};

        document.getElementById('active-model-badge').innerText = currentModel.name || 'Resident';
        document.getElementById('modal-model-name').innerText = currentModel.name || 'default';

        const listEl = document.getElementById('models-list');
        listEl.innerHTML = '';

        discoveredModels.forEach(m => {
          const card = document.createElement('div');
          card.className = 'model-card' + (m.path === currentModel.path ? ' active' : '');
          card.onclick = () => selectModel(m.path, card);

          const moeTag = m.is_moe ? '<span class="meta-tag moe">MoE</span>' : '';
          card.innerHTML = `
            <div class="model-title">${m.name}</div>
            <div class="model-meta">
              <span class="meta-tag">${m.size_gb} GB</span>
              <span class="meta-tag">${m.format}</span>
              ${moeTag}
            </div>
          `;
          listEl.appendChild(card);
        });

        if (currentModel.path) {
          selectedModelPath = currentModel.path;
        }
      } catch (e) {
        console.error("Failed to load models:", e);
      }
    }

    function selectModel(path, cardEl) {
      selectedModelPath = path;
      document.querySelectorAll('.model-card').forEach(c => c.classList.remove('active'));
      cardEl.classList.add('active');
    }

    // Apply configuration and reload model
    async function applyConfiguration() {
      const btn = document.getElementById('apply-btn');
      btn.innerText = 'Loading Model into Budget...';
      btn.disabled = true;

      const payload = {
        model_path: selectedModelPath,
        budget_gb: parseFloat(document.getElementById('budget-gb').value),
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
        if (data.status === 'ok') {
          btn.innerText = 'Model Loaded Successfully!';
          setTimeout(() => {
            btn.innerText = 'Apply & Reload Model';
            btn.disabled = false;
          }, 1500);
          loadDiscoveredModels();
        } else {
          alert('Error loading model: ' + (data.error || 'Unknown'));
          btn.innerText = 'Apply & Reload Model';
          btn.disabled = false;
        }
      } catch (e) {
        alert('Network error: ' + e);
        btn.innerText = 'Apply & Reload Model';
        btn.disabled = false;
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
    }

    // Send chat message
    async function sendMessage() {
      if (isGenerating) return;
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
      document.getElementById('send-btn').innerText = '...';

      let accumulated = '';
      const t0 = performance.now();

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
                assistantBubble.innerHTML = formatMarkdown(accumulated);
                scrollToBottom();
              } catch (err) {}
            }
          }
        }

        const elapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
        chatHistory.push({ role: 'assistant', content: accumulated });

        // Add telemetry pill
        const telemDiv = document.createElement('div');
        telemDiv.className = 'telemetry-bar';
        telemDiv.innerHTML = `<span class="telemetry-pill">⏱ ${elapsedSec}s</span><span class="telemetry-pill">Model: ${document.getElementById('active-model-badge').innerText}</span>`;
        assistantBubble.parentElement.appendChild(telemDiv);

      } catch (err) {
        assistantBubble.innerHTML = '<span style="color: #ef4444;">Error communicating with local server: ' + err + '</span>';
      } finally {
        isGenerating = false;
        document.getElementById('send-btn').innerText = 'Send';
        scrollToBottom();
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
      scrollToBottom();
      return bubbleDiv;
    }

    function scrollToBottom() {
      const el = document.getElementById('chat-messages');
      el.scrollTop = el.scrollHeight;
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
      loadDiscoveredModels();
    });
  </script>
</body>
</html>
"""
