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
            const closedMatch = rawOutput.match(/<think>([\s\S]*?)<\/think>([\s\S]*)/i);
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
              const openMatch = rawOutput.match(/<think>([\s\S]*)/i);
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
      updateClaudeSetupSnippet();
    }

    function shellQuote(value) {
      return "'" + String(value).replace(/'/g, "'\\''") + "'";
    }

    async function updateClaudeSetupSnippet() {
      const codeEl = document.getElementById('claude-setup-snippet');
      const noteEl = document.getElementById('claude-context-note');
      if (!codeEl) return;
      const copyButton = codeEl.parentElement.querySelector('.copy-code-btn');
      if (copyButton) copyButton.disabled = true;
      codeEl.textContent = 'Loading model configuration...';

      try {
        const response = await fetch('/api/models');
        if (!response.ok) throw new Error('Could not read loaded model settings');
        const data = await response.json();
        const current = data.current_model || {};
        const lines = [
          `export ANTHROPIC_BASE_URL=${shellQuote(window.location.origin)}`,
          'export ANTHROPIC_API_KEY=llmrt',
        ];
        if (current.name) lines.push(`export ANTHROPIC_MODEL=${shellQuote(current.name)}`);
        if (Number.isInteger(current.context_window) && current.context_window > 0) {
          lines.push(`export CLAUDE_CODE_MAX_CONTEXT_TOKENS=${shellQuote(current.context_window)}`);
          // Keep room for a full model response and tool results before Claude Code compacts.
          // Claude Code requires this window to be at least 100k tokens.
          const compactWindow = current.context_window - 32000;
          if (compactWindow >= 100000) {
            lines.push(`export CLAUDE_CODE_AUTO_COMPACT_WINDOW=${shellQuote(compactWindow)}`);
          }
        }
        lines.push('claude');
        codeEl.textContent = lines.join('\n');

        if (noteEl) {
          if (current.name && Number.isInteger(current.context_window) && current.context_window > 0) {
            const compactWindow = current.context_window - 32000;
            const compactNote = compactWindow >= 100000
              ? ` Auto-compaction starts near ${compactWindow.toLocaleString()} tokens to leave room for tool results.`
              : '';
            noteEl.textContent = `The copied command sets Claude Code to ${current.context_window.toLocaleString()} tokens, limited by this model's configured KV budget and context window.${compactNote}`;
          } else if (current.name) {
            noteEl.textContent = `The copied command selects ${current.name}. No context override is available for this model.`;
          } else {
            noteEl.textContent = 'Load a model first. The copied command will include its model ID and effective context limit.';
          }
        }
      } catch (error) {
        codeEl.textContent = [
          `export ANTHROPIC_BASE_URL=${shellQuote(window.location.origin)}`,
          'export ANTHROPIC_API_KEY=llmrt',
          'claude',
        ].join('\n');
        if (noteEl) noteEl.textContent = `Could not load the model context setting: ${error.message}`;
      } finally {
        if (copyButton) copyButton.disabled = false;
      }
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
      if (settings.show_reasoning !== undefined) {
        const sr = document.getElementById('show-reasoning-toggle');
        if (sr) sr.checked = !!settings.show_reasoning;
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
        show_reasoning: document.getElementById('show-reasoning-toggle')?.checked || false,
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
        show_reasoning: document.getElementById('show-reasoning-toggle')?.checked || false,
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
        alert(`Cannot load ${selectedModel.name}:\n\n${selectedModel.unsupported_reason}`);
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
        show_reasoning: document.getElementById('show-reasoning-toggle')?.checked || false,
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
          alert('Error loading model:\n\n' + errText);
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
      let accumulatedReasoning = '';
      let renderScheduled = false;
      const t0 = performance.now();

      const thinkingToggle = document.getElementById('chat-thinking-toggle');
      const showReasoning = thinkingToggle ? !!thinkingToggle.checked : false;
      const maxTokens = parseInt(document.getElementById('chat-max-tokens')?.value || '1024');

      function scheduleUpdate() {
        if (!renderScheduled) {
          renderScheduled = true;
          requestAnimationFrame(() => {
            assistantBubble.innerHTML = formatMarkdown(accumulated, false, accumulatedReasoning, showReasoning);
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
            max_tokens: maxTokens,
            include_reasoning: showReasoning,
            show_reasoning: showReasoning,
            skip_thinking: !showReasoning,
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
          const lines = sseBuffer.split('\n');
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
                const reasoningDelta = parsed.choices?.[0]?.delta?.reasoning_content || '';
                if (reasoningDelta && showReasoning) {
                  accumulatedReasoning += reasoningDelta;
                  scheduleUpdate();
                }
                if (delta) {
                  accumulated += delta;
                  scheduleUpdate();
                }
              } catch (err) {}
            }
          }
        }

        if (sseBuffer.trim().startsWith('data: ')) {
          const dataStr = sseBuffer.trim().slice(6).trim();
          if (dataStr !== '[DONE]') {
            try {
              const parsed = JSON.parse(dataStr);
              const delta = parsed.choices?.[0]?.delta?.content || '';
              const reasoningDelta = parsed.choices?.[0]?.delta?.reasoning_content || '';
              if (reasoningDelta && showReasoning) accumulatedReasoning += reasoningDelta;
              if (delta) accumulated += delta;
            } catch (err) {}
          }
        }

        // Final atomic render on completion
        assistantBubble.innerHTML = formatMarkdown(accumulated, true, accumulatedReasoning, showReasoning);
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
      bubbleDiv.innerHTML = formatMarkdown(content, true, '', false);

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
      html = html.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (match, lang, code) => {
        return `<pre><button class="copy-code-btn" onclick="copySnippet(this)">Copy</button><code>${code.trim()}</code></pre>`;
      });

      // Inline code
      html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

      // Bold & Italic
      html = html.replace(/\*\*([^\*]+)\*\*/g, '<strong>$1</strong>');
      html = html.replace(/\*([^\*]+)\*/g, '<em>$1</em>');

      // Paragraph newlines
      html = html.replace(/\n/g, '<br>');
      return html;
    }

    function formatMarkdown(text, isDone = false, reasoningText = '', showReasoning = false) {
      let thoughtHtml = '';

      if (showReasoning) {
        if (reasoningText) {
          const cleanThoughts = escapeHtml(reasoningText.trim());
          if (isDone) {
            thoughtHtml = `<details class="thought-box"><summary>💭 Thought Process (Click to expand)</summary><div class="thought-content">${cleanThoughts}</div></details>`;
          } else {
            thoughtHtml = `<details class="thought-box" open><summary><span class="thinking-dot"></span> 💭 Thinking...</summary><div class="thought-content">${cleanThoughts}</div></details>`;
          }
        } else if (text && (/<think>/i.test(text) || /<thought>/i.test(text))) {
          const closedMatch = text.match(/<(think|thought)>([\s\S]*?)<\/\1>/i);
          if (closedMatch) {
            const cleanThoughts = escapeHtml(closedMatch[2].trim());
            thoughtHtml = `<details class="thought-box"><summary>💭 Thought Process (Click to expand)</summary><div class="thought-content">${cleanThoughts}</div></details>`;
            text = text.replace(/<(think|thought)>[\s\S]*?<\/\1>\s*/gi, '');
          } else {
            const openMatch = text.match(/<(think|thought)>([\s\S]*)$/i);
            if (openMatch) {
              const cleanThoughts = escapeHtml(openMatch[2].trim());
              if (isDone) {
                thoughtHtml = `<details class="thought-box" open><summary>💭 Thought Process (Token limit reached)</summary><div class="thought-content">${cleanThoughts}</div></details>`;
              } else {
                thoughtHtml = `<details class="thought-box" open><summary><span class="thinking-dot"></span> 💭 Thinking...</summary><div class="thought-content">${cleanThoughts}</div></details>`;
              }
              text = text.replace(/<(think|thought)>[\s\S]*$/gi, '');
            }
          }
        }
      } else if (text) {
        // showReasoning is false: ensure ANY embedded tags are stripped completely
        text = text.replace(/<(think|thought|reasoning)>[\s\S]*?<\/\1>\s*/gi, '');
        text = text.replace(/<\|thought\|>[\s\S]*?<\|\/thought\|>\s*/gi, '');
        text = text.replace(/\[(THINK|THOUGHT|REASONING)\][\s\S]*?\[\/\1\]\s*/gi, '');
        text = text.replace(/<(think|thought|reasoning)>[\s\S]*$/gi, '');
        text = text.replace(/^[\s\S]*?<\/(think|thought|reasoning)>\s*/gi, '');
      }

      if (!text && !thoughtHtml) return '';
      const bodyHtml = renderMarkdownBody((text || '').trim());
      return thoughtHtml ? (thoughtHtml + bodyHtml) : bodyHtml;
    }

    // Init on load
    window.addEventListener('DOMContentLoaded', () => {
      setupScrollTracking();
      loadSettings();
      loadDiscoveredModels();
      pollTelemetry();
      setInterval(pollTelemetry, 3000);
    });
