# Local LLM Runtime (`llmrt`)

Run capable open-weight language models locally when they don’t fit in available accelerator memory.

`llmrt` coordinates **NVMe SSD, Host RAM, and Accelerator Memory into a single active memory hierarchy**. Instead of requiring entire multi-billion parameter models to fit inside GPU VRAM or unified memory upfront, `llmrt` streams weights on demand, predicts upcoming tensor requirements via execution DAG analysis, and pipelines weight transfers concurrently with tensor compute.

The runtime is designed with a **modular architecture** where the storage hierarchy, prefetching, and memory management are portable, with execution currently targeting **Apple Silicon (MLX & Metal unified memory)** as its primary hardware backend. A CPU-based `SimulatedDeviceBackend` is included for testing and validation, but production model inference currently requires Apple Silicon.

---

## Why `llmrt`?

When running models locally, available accelerator memory is often the hard bottleneck:
- A 30B+ or MoE model may require 24–64 GB of memory, exceeding the capacity of standard developer laptops and workstations.
- Traditional runtimes crash with Out-Of-Memory (OOM) errors or stall during bulk disk paging.

`llmrt` solves this with an execution-aware storage and memory pipeline:
- **Hierarchical Tiering**: Automatically tiers tensor data across fast storage (NVMe SSD), host RAM cache (`ByteLRUCache`), and accelerator device memory (`DeviceCache`).
- **Execution-Aware Prefetching**: Uses model graph dependencies to prefetch upcoming weight tensors while current layers compute, hiding I/O transfer latency.
- **Dynamic Eviction Under Hard Budgets**: Safely evicts finished weights to adhere strictly to user-specified device memory limits (e.g. `--budget-gb 2.0`), avoiding OOMs.
- **MoE Expert Streaming & Quantization**: Dynamically routes and streams active Mixture-of-Experts weights on demand, complemented by group-wise INT4/INT8 weight quantization.
- **Speculative & Long-Context Acceleration**: Integrated n-gram prompt-lookup speculative decoding, tiled chunked attention, and StreamingLLM attention sinks for bounded KV memory over infinite token streams.
- **Local Inference APIs**: Provides OpenAI Chat Completions, Anthropic Messages, and Responses API endpoints, including client-mediated tool calls for coding agents.

---

## How `llmrt` Compares

| Feature | `llmrt` | Typical Local Servers (Ollama / LM Studio / mlx-lm) |
| :--- | :--- | :--- |
| **Hard Device Memory Budget** | Explicit `--budget-gb` ceiling with dynamic eviction | Loads full model into RAM/VRAM or falls back to OS swap |
| **Independent KV Cache Budget** | Separate `--kv-budget-mb` + StreamingLLM attention sinks | Coupled to context length; can OOM on long agent sessions |
| **Large / MoE Models** | Streams active experts & tiers weights across NVMe → RAM → GPU | Requires model to fit in memory or stalls on OS paging |
| **Coding Agent Integration** | Built-in `/v1/messages`, `/v1/responses`, `/v1/chat/completions` + `llmrt launch` | Usually OpenAI-only or requires external proxies/config |
| **App-First Management** | Built-in Web UI for model loading, memory breakdown, and profiles | Separate desktop app or CLI-only |

---

## Quickstart

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/kushsp11/local-llm-runtime.git
cd local-llm-runtime

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install base package (includes numpy, tokenizers, huggingface_hub, tqdm)
pip install -e .

# On Apple Silicon (macOS), install MLX and mlx-lm for GPU acceleration and hybrid/MoE models:
pip install -e ".[apple-silicon]"
```

### 2. Download a Model (Optional)

You can download any supported Safetensors model from Hugging Face Hub using the built-in `pull` command:

```bash
# Download SmolLM2-135M to models/SmolLM2-135M
llmrt pull HuggingFaceTB/SmolLM2-135M --dest models/SmolLM2-135M

# Or download a larger instructed model
llmrt pull mlx-community/Llama-3.2-3B-Instruct --dest models/Llama-3.2-3B-Instruct
```

### 3. Run Inference Under a Strict Device Memory Budget

Run text generation on an open model with an explicit device memory limit (e.g., 2 GB device budget, with optional independent `--kv-budget-mb` for KV caching):

```bash
# Generate text within a 2.0 GB device memory budget
llmrt generate \
    --model models/SmolLM2-135M \
    --prompt "Explain quantum entanglement in simple terms:" \
    --budget-gb 2.0 \
    --max-tokens 100
```

Enable group-wise INT4 quantization and speculative decoding for accelerated streaming:

```bash
llmrt generate \
    --model models/Llama-3.2-3B-Instruct \
    --prompt "Write a Python script to calculate Fibonacci numbers:" \
    --budget-gb 4.0 \
    --quantize \
    --speculative \
    --max-tokens 150
```

### 4. Launch Local Server & App-First Web UI

`llmrt` is designed around an **app-first management workflow**. The built-in Web UI is the primary hub for managing local models, inspecting hardware memory breakdown in real-time, configuring per-model engine options, saving profiles, and connecting external developer tools:

```bash
# Start server on loopback (default: http://127.0.0.1:8000)
llmrt serve --budget-gb 4.0

# Or launch the server and automatically open the Web UI in your default browser:
llmrt ui --budget-gb 4.0

# Launch Claude Code or Codex directly against the running llmrt server:
llmrt launch claude
llmrt launch codex
llmrt launch codex_app
```

The server provides:
- **OpenAI-Compatible Chat Completions**: `POST /v1/chat/completions`
- **Anthropic Messages API**: `POST /v1/messages` (text, streaming, and `tool_use` blocks)
- **OpenAI Responses API**: `POST /v1/responses` (text, streaming, and function-call items)
- **Model & Profile Management REST APIs**: `GET /api/settings`, `POST /api/settings`, `POST /api/profiles/switch`, `POST /api/profiles/save`, `DELETE /api/profiles`, `POST /api/integrations/check`

---

## App-Managed Customization & Settings Profiles

`llmrt` exposes separate runtime budgets to help control memory use and reduce unexpected system paging:

### Memory Budgets Explained

- **Runtime Device Memory Limit (`--budget-gb` / `budget_gb`)**:
  This is the strict memory ceiling enforced on the **Metal Unified Device Memory** cache for active weights and execution scratch buffers. It is **not** a disk allocation, nor is it your total host system RAM allocation. Weights exceeding this limit are dynamically staged from SSD/RAM and evicted on demand.
- **KV Cache Budget (`--kv-budget-mb` / `kv_budget_mb`)**:
  Configured separately in MB (or disabled/unbounded). Manages attention key/value tensors independently of model weights, allowing you to run long contexts with StreamingLLM attention sinks and tiled chunked attention without unbounded growth.
- **Total System RAM**:
  Host memory used for the operating system, disk page caches, and `llmrt`'s `ByteLRUCache` host staging layer.

### Per-Model Settings & Customization

The Web UI lets you configure fine-grained settings per model:
- **Execution Mode**: `adaptive` (auto-tunes based on memory pressure), `pipelined` (asynchronous prefetch overlapped with compute), or `segmented` (layer-by-layer sequential execution for ultra-low memory footprints).
- **Group-Wise Weight Quantization**: Select `None`, `INT4`, or `INT8` with configurable block sizes (`32`, `64`, `128`) to dramatically reduce memory bandwidth and working set sizes.
- **Speculative Decoding**: Enable n-gram prompt-lookup drafters with configurable lookahead length ($K$) to achieve 1.3–2.0× faster decoding on conversational or code-completion tasks.
- **Repetition Penalty**: Tune frequency penalties (e.g. `1.1`) to prevent repetitive degenerate token sequences.
- **Keep Model Loaded**: Prevent the runtime from automatically unloading the selected model while idle. Individual weights may still be streamed and evicted to honor the device memory limit.
- **Idle Auto-Unload**: Optionally unload an idle model after $N$ minutes to free memory. It is disabled by default.

### Model Reasoning & Thinking Suppression

Reasoning models (e.g., DeepSeek-R1, QwQ, Qwen-Math, and specialized fine-tunes) frequently generate internal thinking scratchpads:
- **Default Suppression**: By default, `llmrt` automatically detects and suppresses internal reasoning tokens and tags in both streamed and non-streamed responses across all endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/completions`) and the Web UI. The user-facing answer following the reasoning block is preserved cleanly.
- **Zero-Flicker Streaming**: Split or incomplete reasoning markers (e.g. tokens split as `<`, `th`, `ink>`) are buffered and filtered without briefly flashing thought content to the client.
- **Supported Markers**: `<think>...</think>`, `<thought>...</thought>`, `<reasoning>...</reasoning>`, `<|thought|>...</|thought|>`, `<|begin_of_thought|>...<|end_of_thought|>`, `[THINK]...[/THINK]`, `[THOUGHT]...[/THOUGHT]`, `[REASONING]...[/REASONING]`, and prompt-prefixed reasoning blocks.
- **Opt-in Reasoning**:
  - **Web UI**: Check the **🧠 Show Model Reasoning (Opt-in)** toggle below the chat input to render thought processes in an expandable `<details>` dropdown.
  - **API**: Pass `"include_reasoning": true` (or `"show_reasoning": true`) in your request payload, or send `x-llmrt-include-reasoning: true` as an HTTP header. When enabled, `/v1/chat/completions` populates `reasoning_content` and `/v1/messages` emits Anthropic `thinking` blocks.

### Named Profiles & Persistence

Settings are managed via named profiles (`default` / Balanced, `low_memory`, and `performance`) or custom user profiles:
- **Precedence Order**: When a model is loaded, settings are resolved using:
  $$\text{Per-Model Overrides} \longrightarrow \text{Active Profile Defaults} \longrightarrow \text{Global Safe Fallbacks}$$
- **Atomic Persistence**: Settings and custom profiles persist across server restarts in `~/.llmrt/settings.json` (configurable via `LLMRT_SETTINGS_PATH`).
- **Load Status Indicator**: The UI header displays the currently loaded model badge, load/unload status dot, and live device vs. KV vs. Mac RAM telemetry. Settings are applied when you load or reload a model; choose whether to persist per-model values.

---

## Developer Tool Integrations

`llmrt` integrates with major AI coding assistants and development tools. Open the **Integrations** modal in the Web UI for one-click setup guides and live connection verification.

> [!IMPORTANT]
> **Safety Guarantee**: `llmrt` never silently modifies your shell RC files or user configuration files (such as `~/.codex/config.toml` or `~/.continue/config.json`). We display exact, copyable configurations and provide in-app live connection checks so you have complete visibility.

### 1. Claude Code Setup

Claude Code connects through the Anthropic Messages API (`/v1/messages`). When tools are provided, `llmrt` includes their schemas in the model prompt and returns recognized calls as Anthropic `tool_use` blocks. Claude Code executes its own tools and sends results back as `tool_result` blocks; `llmrt` does not run shell or filesystem operations itself.

Set the environment variable pointing Claude Code to your `llmrt` server:

```bash
# If using default loopback without API key:
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="dummy"

# Launch Claude Code
claude
```

`GET http://127.0.0.1:8000/v1/models` lists the installed, supported model IDs. Set Claude Code's `ANTHROPIC_MODEL` to one of those IDs to select a model; `llmrt` loads it on the first request and applies that model's saved settings:

```bash
export ANTHROPIC_MODEL="Qwen2.5-Coder-7B-Instruct"
claude
```

You can also pass the ID with `claude --model <model-id>`. The Claude Code model picker is managed by Claude Code; llmrt does not populate that picker dynamically.

For a custom model ID, Claude Code may assume a smaller context window than the model supports. Set its context override to the model's actual limit. For example, Qwen3.6-35B-A3B-MLX-4bit advertises 262,144 tokens; the matching per-model KV budget in llmrt must also have enough memory (about 6 GB for that model):

```bash
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="262144"
```

This tells Claude Code when to compact; it does not increase the model's own context limit or llmrt's KV budget. Configure the model's KV budget in **Settings → KV cache budget**, then reload the model for the new allocation to take effect. llmrt estimates hybrid-model KV growth from full-attention layers only.

If you launched `llmrt` with an API key (`--api-key your-token`):
```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="your-token"
claude
```

**Model Check**: Click **Test Claude Connection** in the Web UI Integrations modal to verify that the loaded model can generate text. Tool selection depends on the model following the supplied tool schema and prompt.

### 2. OpenAI Codex CLI Setup

OpenAI Codex requires the **OpenAI Responses API** (`/v1/responses` or `/responses`) using `wire_api = "responses"`.

> [!WARNING]
> Calling `/v1/chat/completions` does **not** work for Codex. `llmrt` returns Responses API function-call items when the model emits a recognized tool request. Codex executes its own tools and sends results back as `function_call_output` input items; `llmrt` does not run shell or filesystem operations itself.
> Furthermore, Codex ignores project-local `.codex/config.toml` files for security. You must add the provider to your user configuration at `~/.codex/config.toml`.

Add the following to your `~/.codex/config.toml`:

```toml
# Use an ID listed by GET http://127.0.0.1:8000/v1/models.
model = "Qwen2.5-Coder-7B-Instruct"
model_provider = "llmrt"

[model_providers.llmrt]
name = "Local LLMRT"
base_url = "http://127.0.0.1:8000/v1"
wire_api = "responses"

[profiles.local]
model_provider = "llmrt"
```

Then run Codex with your local profile:
```bash
codex --profile local
```

Codex sends the configured model ID with each Responses API request. llmrt loads that installed model on demand and applies its saved per-model settings, so changing `model` selects a different catalog entry.

**Model Check**: Click **Test Codex Connection** in the Web UI Integrations modal to verify that the loaded model can generate text. Tool selection depends on the model following the supplied tool schemas and prompt.

### 3. Continue Extension Setup

For the [Continue](https://continue.dev/) extension in VS Code or JetBrains, configure `~/.continue/config.json`:

```json
{
  "models": [
    {
      "title": "LLMRT Local",
      "provider": "openai",
      "model": "Qwen2.5-Coder-7B-Instruct",
      "apiBase": "http://127.0.0.1:8000/v1"
    }
  ]
}
```

### 4. ChatGPT Desktop / OpenAI SDK Setup

For tools or scripts using the standard OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="not-needed-for-localhost"
)

response = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True
)
for chunk in response:
    print(chunk.choices[0].delta.content or "", end="")
```

---

## Compatibility Limits & Honest Capabilities

- **Primary Hardware Backend**: Model execution and Metal kernel operations are optimized for **Apple Silicon** (M1/M2/M3/M4) via MLX. A CPU-based `SimulatedDeviceBackend` is included for testing and validation on non-Mac environments, but production inference requires Apple Silicon.
- **Model Formats**: Directly loads Hugging Face **Safetensors** models (dense LLaMA, Mistral, Qwen, SmolLM, and sparse MoE architectures). Raw binary `.gguf` formats are not natively loaded; download the Safetensors repository variant instead.
- **Tool Execution Boundary**: Claude Code and Codex receive structured tool requests and return tool results through their APIs. The clients retain control of tool permissions and execute operations locally; `llmrt` only formats requests and incorporates returned results into later prompts.
- **Device Budget Enforcement**: `llmrt` guarantees active weight tensors adhere to `--budget-gb`. KV-cache memory is allocated separately; enable `--kv-budget-mb` or attention sink streaming for long sessions.

---

## How It Works: The Storage-to-Compute Hierarchy

```text
               Model Safetensors (NVMe SSD)
                            |
                            v
               SafetensorsParser (Header-only)
                            |
                            v
                      ModelManifest
                     /             \
            ModelConfig       TensorMetadata (Physical Offset/Length)
                                    |
                                    v
                       Architecture Adapters (LLaMA, Qwen, MoE)
                                    |
                                    v
                        ExecutionGraph (DAG)
                                    |
                                    v
                            ExecutionPlanner
                                    |
                                    v
                        TensorDependencyPlanner
                                    |
                                    v
                     PrefetchEngine (Execution-Aware)
                                    |
                               MemoryManager
                              /            \
                             /              \
                            v                v
                       Host RAM        Device Memory
                     ByteLRUCache       DeviceCache
                            |                |
                            |                v
                            |          Device Backend
                            |       (Apple Silicon MLX /
                            v        Simulated Fallback)
                    AsyncTensorStore
                            |
                       TensorStore
                            |
                        NVMe SSD
```

### Architectural Principles

1. **Separation of Concerns**:
   - The execution graph never reads files or interacts with OS descriptors directly.
   - The memory manager and prefetch engine coordinate RAM caching without executing tensor compute.
   - The storage layer treats tensors as raw byte records without transformer or graph awareness.
2. **Dependency-Driven vs Sequential Order**:
   - Sequential prefetching assumes model weights are laid out in execution order. In complex architectures (branching, skip connections, MoE routing, residual joins), physical layout differs from execution order. Execution-aware prefetch retrieves only tensors required by upcoming graph nodes.
3. **Cache Headroom Budgeting**:
   - Prefetch candidate queues are constrained by available cache budget, preventing excessive lookahead from evicting tensors before they are consumed.
4. **Backend Architecture & Target Hardware**:
   - Hardware acceleration: **Apple Silicon** via `AppleSiliconDeviceBackend` and MLX Metal compute.
   - Simulation & validation: `SimulatedDeviceBackend` enables pipeline logic, CI test suites, and mock tensor flow validation across environments, while real end-to-end model inference currently runs on Apple Silicon.

---

## Key Capabilities

- **Weight Streaming & Dynamic Memory Budgets**: Run models larger than available accelerator memory via layer-wise and tensor-wise demand streaming.
- **MoE Expert Streaming**: Route and stage sparse mixture-of-experts parameters on demand, reducing active parameter footprint.
- **Group-wise Quantization**: INT4 and INT8 weight packing and dequantization kernels reduce memory bandwidth and working set size.
- **Speculative Decoding**: Prompt-lookup drafter proposes $K$-token candidate sequences verified sequentially with target decoders for 1.3–2.0× speedups.
- **Attention Sinks & Tiled Attention**: StreamingLLM preservation and tiled attention prevent KV-cache explosion during extended contexts.
- **OpenAI & Anthropic Compatible API**: Direct support for `/v1/chat/completions`, `/v1/messages`, and server-sent event (SSE) streaming for developer tools and the browser UI.

---

## Development & Verification Benchmarks

### Storage & Prefetch Benchmarks

```bash
# Storage baseline throughput
python benchmarks/storage_benchmark.py --pattern sequential
python benchmarks/storage_benchmark.py --pattern random

# Predictive prefetching benchmark
python benchmarks/prefetch_benchmark.py --tensor-size-mb 4 --tensors 128 --passes 2 --prefetch-window 4 --compute-ms 2

# Execution-aware prefetching on non-sequential DAGs
python benchmarks/execution_prefetch_benchmark.py --workload non_sequential --compute-ms 2.0 --io-delay-ms 1.0
```

### Hardware Verification & Device Memory

```bash
# Inspect Apple Silicon hardware backend & unified memory
llmrt device-info

# Run Apple Silicon staging and Metal kernel benchmarks
llmrt benchmark apple-device --warmup 3 --repeats 10

# Test device memory budget compliance
llmrt benchmark device-memory --device-capacity-mb 8.0 --tensor-size-mb 2.0
```

#### Typical M3B Memory Benchmark Results (Deliberately Non-Sequential Workload)

| Metric | Mode A (Serialized) | Mode B (Sequential) | Mode C (Execution-Aware) |
| :--- | :--- | :--- | :--- |
| **Elapsed Wall-Clock** | 0.0321 s | 0.0219 s | **0.0211 s** |
| **p50 Step Latency** | 5.36 ms | 2.62 ms | **2.55 ms** |
| **p95 Step Latency** | 5.42 ms | 6.09 ms | **5.85 ms** |
| **Demand Transfers** | 6 | 2 | **2** |
| **Prefetch Transfers**| 0 | 9 | **5** |
| **Total Transfers**   | 6 | 11 | **7** |
| **Useful Prefetches** | 0 | 4 | **4** |
| **Unused (Wasted) Prefetches** | 0 | 5 (wasted noise) | **1** |
| **Useful Prefetch Ratio** | N/A | 44.4% | **80.0%** |
| **Device Evictions**  | 2 | 7 | **3** |
| **Peak Device Memory**| 8.00 MB | 8.00 MB | **8.00 MB** |
| **Speedup vs Serialized** | baseline | 31.8% | **34.3%** |
| **Transfer Reduction vs Sequential**| N/A | baseline | **36.4% reduction** (11 -> 7) |
| **Wasted Prefetch Reduction** | N/A | baseline | **80.0% reduction** (5 -> 1) |

---

## Testing

Run the full verification test suite:

```bash
PYTHONPATH=. pytest tests/
```
