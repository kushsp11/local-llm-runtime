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
- **Drop-in OpenAI & Anthropic Server**: Provides standard endpoints (`/v1/chat/completions` and `/v1/messages`) for client integrations and developer tooling (e.g., Claude Code), paired with an interactive browser dashboard.

---

## Quickstart

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/kushsp11/local-llm-runtime.git
cd local-llm-runtime

# Create virtual environment and install
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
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

### 4. Launch Local Server & Interactive Web UI

`llmrt` includes a local server implementing OpenAI-compatible (`/v1/chat/completions`) and Anthropic-compatible (`/v1/messages`) endpoints:

```bash
# Start server on loopback (default: http://127.0.0.1:8000)
llmrt serve --budget-gb 4.0

# Or launch the server and automatically open the Web UI in your default browser:
llmrt ui --budget-gb 4.0 --open-browser
```

To configure Claude Code against `llmrt`:
```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
```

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
