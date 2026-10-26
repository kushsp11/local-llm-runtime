# Local LLM Runtime

Experimental local inference runtime focused on treating NVMe SSD, RAM and accelerator memory as a coordinated hierarchy.

## Current milestone
 
- **M6 — Real Model Integration: Tokenizer + Logits Head + Autoregressive Generation (Closed with Qualifications)**

- **End-to-End Inference Path**: Bridges the entire pipeline from raw prompt text to generated tokens:
  `Text → Tokenizer → Token IDs → Embedding → Multi-Layer Decoder → Final RMSNorm → LM Head → Logits → Greedy Argmax → Next Token → KV Cache → Repeat`
- **Tokenizer Abstraction & Fixture**: `Tokenizer` protocol and `DeterministicTokenizer` for zero-ambiguity testing and round-trip fidelity.
- **Real Embedding Layer**: Safetensors-backed `model.embed_tokens.weight` integrated into the storage, host RAM, and device memory hierarchy.
- **Final RMSNorm & LM Head**: Real `model.norm.weight` and `lm_head.weight` projecting hidden states to vocabulary logits with independent CPU verification.
- **Two-Phase Generation Loop**:
  - *Phase A (Prompt Prefill)*: Multi-token sequence pass through all layers, populating per-layer KV caches.
  - *Phase B (Incremental Decode)*: Single-token step through all layers, strictly reading historical K/V and appending 1 new key/value per layer.
- **No Historical Recomputation**: Verified that decode step requires exactly 1 Q, 1 K, and 1 V projection per layer per token.
- **Bit-Exact Token Matching**: Deterministic greedy decoding produces identical token sequences between Apple Silicon MLX GPU execution and an independent pure-Python CPU reference oracle (`CPUReferenceMath.generate_greedy`).
- **Constrained-Memory Weight Streaming**: Generates identical tokens even when device memory budget ($12\text{ KB}$) is less than $1/14$th of total model weights ($173\text{ KB}$), with active eviction and zero OOMs.
- **Execution-Aware Prefetch Telemetry**: Explicit separation of demand and prefetch transfers with measured useful prefetch efficiency.
- **Zero CPU Fallback**: All operations (embedding gather, decoder layers, RMSNorm, linear projections, argmax) execute on Apple Silicon GPU.
- **160/160 Unit Tests Passing**: Complete backward compatibility across M0–M6.


## Architecture

```text
               Real Model File (Safetensors)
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
                       LlamaArchitectureAdapter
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
                            |       (Simulated / Hardware)
                            v
                    AsyncTensorStore
                            |
                       TensorStore
                            |
                        NVMe SSD
```

### Architectural Principles

1. **Separation of Concerns**:
   - The execution graph never reads files or interacts with OS descriptors.
   - The memory manager and prefetch engine coordinate RAM caching without executing tensor compute.
   - The storage layer treats tensors as raw byte records without transformer or graph awareness.
2. **Dependency-Driven vs Sequential Order**:
   - Sequential prefetching assumes model weights are laid out in execution order. In complex architectures (branching, skip connections, MoE routing, residual joins), physical layout differs from execution order. Execution-aware prefetch retrieves only tensors required by upcoming graph nodes.
3. **Cache Headroom Budgeting**:
   - Prefetch candidate queues are constrained by available cache budget, preventing excessive lookahead from evicting tensors before they are consumed.

## Benchmarks

### 1. Storage Baseline Benchmark (M0)

```bash
python benchmarks/storage_benchmark.py --pattern sequential
python benchmarks/storage_benchmark.py --pattern random
```

### 2. Prefetch Benchmark (M1)

Compare baseline (synchronous demand-paged SSD reads) with predictive prefetching concurrent with simulated compute:

```bash
python benchmarks/prefetch_benchmark.py \
    --tensor-size-mb 4 \
    --tensors 128 \
    --passes 2 \
    --prefetch-window 4 \
    --compute-ms 2
```

### 3. Execution-Aware Prefetch Benchmark (M2)

Compare baseline (No Prefetch), sequential physical prefetch (M1), and graph execution-aware prefetch (M2) on a non-sequential model DAG:

```bash
python benchmarks/execution_prefetch_benchmark.py --workload non_sequential --compute-ms 2.0 --io-delay-ms 1.0
```

Or via CLI:

```bash
python -m llmrt benchmark execution-prefetch --workload non_sequential --compute-ms 2.0 --io-delay-ms 1.0
```

### 4. Real Model Manifest & Execution Graph Benchmark (M3A)

Parse real Safetensors metadata (header-only, zero tensor payload loading), construct the LLaMA execution DAG, and measure dependency-aware prefetch candidate generation:

```bash
python -m llmrt benchmark real-model-manifest --layers 12 --hidden-dim 256 --intermediate-dim 512
```

Or run directly:

```bash
python benchmarks/real_model_manifest_benchmark.py --layers 12 --hidden-dim 256 --intermediate-dim 512
```

### Running M3B Device Memory Benchmark

```bash
# Via CLI command
python -m llmrt benchmark device-memory --device-capacity-mb 8.0 --tensor-size-mb 2.0 --transfer-latency-ms 2.0 --compute-latency-ms 2.0

# Directly via script
python benchmarks/device_memory_benchmark.py --workload non_sequential
```

#### Typical M3B Benchmark Results (Deliberately Non-Sequential Workload)

| Metric | Mode A (Serialized) | Mode B (Sequential) | Mode C (Execution-Aware) |
| :--- | :--- | :--- | :--- |
| **Elapsed Wall-Clock** | 0.0321 s | 0.0219 s | **0.0211 s** |
| **p50 Step Latency** | 5.36 ms | 2.62 ms | **2.55 ms** |
| **p95 Step Latency** | 5.42 ms | 6.09 ms | **5.85 ms** |
| **Demand Transfers** | 6 | 2 | **2** |
| **Prefetch Transfers**| 0 | 9 | **5** |
| **Total Transfers**   | 6 | 11 | **7** |
| **Useful Prefetches** | 0 | 4 | **4** |
| **Unused (Wasted) Prefetches** | 0 | **5 (wasted noise)** | **1** |
| **Useful Prefetch Ratio** | N/A | 44.4% | **80.0%** |
| **Device Evictions**  | 2 | 7 | **3** |
| **Peak Device Memory**| 8.00 MB | 8.00 MB | **8.00 MB** |
| **Hard Budget Violation** | **NO** | **NO** | **NO** |
| **Speedup vs Serialized (Mode A)** | baseline | 31.8% | **34.3%** |
| **Speedup vs Sequential (Mode B)** | N/A | baseline | **3.7%** |
| **Transfer Reduction vs Sequential**| N/A | baseline | **36.4% reduction** (11 -> 7) |
| **Wasted Prefetch Reduction** | N/A | baseline | **80.0% reduction** (5 -> 1) |

```bash
python -m llmrt device-info
```

### Running M3C Apple Silicon Benchmark

```bash
# Via CLI command (with default warmup=3, repeats=10)
python -m llmrt benchmark apple-device --warmup 3 --repeats 10

# Directly via script
python benchmarks/apple_device_benchmark.py --warmup 3 --repeats 10
```

#### Hardened M3C Benchmark Results (Apple Silicon, 48 GB Unified Memory)

**1. Real Matrix Multiplication Sweep vs CPU Reference (Float32)**

*Methodology: 3 warmup runs, 10 measured repetitions per size. Reports p50 (median) and p95 timings.*

| Matrix Size | CPU p50 (ms) | Device p50 (ms) | Device p95 (ms) | Compute + Sync p50 (ms) | Speedup vs CPU |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **64 × 64** | 0.02 ms | 0.25 ms | 0.78 ms | 0.23 ms | 0.08x (Python overhead dominated) |
| **256 × 256** | 0.04 ms | 0.23 ms | 0.25 ms | 0.22 ms | 0.18x |
| **512 × 512** | 0.20 ms | 0.25 ms | 0.30 ms | 0.20 ms | 0.79x |
| **1024 × 1024** | 0.98 ms | **0.86 ms** | **0.98 ms** | **0.59 ms** | **1.14x** |

*Note: Device p50 includes full round-trip: host bytes → MLX array staging + view allocation + GPU kernel dispatch + stream synchronization (`mx.eval` & `mx.synchronize`) + host readback.*

**2. Unified-Memory Staging Throughput (Framework Ingestion / Readback Rate)**

| Tensor Size | H2D p50 (ms) | H2D p95 (ms) | Effective Ingestion Rate | D2H p50 (ms) | Effective Readback Rate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1 MB** | 0.04 ms | 0.06 ms | 24.78 GB/s | 0.04 ms | 26.14 GB/s |
| **4 MB** | 0.08 ms | 0.11 ms | 46.54 GB/s | 0.08 ms | 48.84 GB/s |
| **16 MB** | 0.27 ms | 0.87 ms | 57.82 GB/s | 0.28 ms | 56.48 GB/s |
| **64 MB** | 1.04 ms | 3.45 ms | 59.83 GB/s | 1.10 ms | 56.78 GB/s |
| **256 MB** | 4.08 ms | 13.76 ms | **61.22 GB/s** | 4.18 ms | **59.76 GB/s** |

*Terminology Note: Ingestion/readback rates describe framework-managed unified-memory buffer copying into and out of accelerator-visible MLX arrays, NOT physical PCIe bus bandwidth.*

**3. Explicit Concurrency & Overlap Experiment (64 MB Staging + CPU Workload + GPU Compute)**

*Workloads: 64 MB host bytes staging, 2.5M CPU hash iterations (~79 ms), 2048×2048 float32 GPU matmul (~2.7 ms).*

| Experiment Phase | Description | Observed p50 (ms) | Observed p95 (ms) |
| :--- | :--- | :--- | :--- |
| **Exp A** | CPU-only workload | 79.26 ms | 79.57 ms |
| **Exp B** | MLX 64 MB staging only | 1.08 ms | 1.22 ms |
| **Exp C** | Serialized: Stage → Synchronize → CPU | 80.13 ms | 80.45 ms |
| **Exp D** | Background Staging (`stage_async()` in worker thread + CPU) | 82.42 ms | 83.21 ms |
| **Exp E** | MLX 2048×2048 GPU matmul compute only | 2.74 ms | 6.60 ms |
| **Exp F** | Concurrent Staging + GPU Compute | 3.54 ms | 3.62 ms |

*Concurrency Analysis*:
- **Expected Serialized Sum (A + B)**: 80.33 ms vs Observed Serialized (Exp C): 80.13 ms.
- **Background Staging (Exp D)**: 82.42 ms (Difference vs Exp C: -2.28 ms due to Python GIL and worker thread coordination).
- **Staging + Compute (Exp F vs B + E)**: 3.54 ms vs 3.82 ms serialized sum.
- **Semantic Qualification**: `stage_async()` achieves concurrency via Python worker thread execution, running host-to-array ingestion and synchronization off the main thread. It is background-thread staging rather than autonomous non-blocking GPU DMA hardware copy engines.


### Running Transformer Layer Benchmark (M4A & M4B)

```bash
# Via CLI command (warmup=3, repeats=10)
python -m llmrt benchmark transformer-layer --warmup 3 --repeats 10

# Directly via script
python benchmarks/transformer_layer_benchmark.py --warmup 3 --repeats 10
```

#### Transformer Layer Benchmark Results (LLaMA Single Decoder Layer on Apple Silicon)

| Mode / Budget Configuration | Layer p50 (ms) | Layer p95 (ms) | Device Transfers | Evictions | Peak Device Mem | Error vs Reference | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CPU Reference Execution Time (Real Attn)** | 4.78 ms | 4.81 ms | N/A | N/A | N/A | 0.0000 | Reference Only |
| **M4B Real Attention (Budget A: 512 KB)** | **3.36 ms** | 4.72 ms | 9 | 0 | 164 KB | 1.086000e-02 | **PASS** |
| **M4B Real Attention (Budget B: 50 KB)** | **3.15 ms** | 3.45 ms | 9 | 8 | 32 KB | 1.086000e-02 | **PASS** |
| **M4A Attention Placeholder (Budget A: 512 KB)**| **2.55 ms** | 2.66 ms | 9 | 0 | 164 KB | 8.940580e-03 | **PASS** |

*Key Findings & Corrections*:
1. **Correctness Status**: MATCHES CPU REFERENCE WITHIN TOLERANCE (`tolerance = 1.500000e-02`, status = PASS). No claims of "exact match" are made for floating-point calculations.
2. **CPU Oracle Distinction**: CPU execution is an unoptimized Python correctness reference oracle, NOT a performance baseline. No CPU speedup claims are asserted.
3. **Terminology**: M4A represents a *LLaMA-style Decoder Layer Pipeline with Attention Placeholder* (`context = V`); M4B implements *Real LLaMA-style self-attention with RoPE and Causal Masking*.
4. **Operation Sequencing**:
   - In M4A (13 device operations): RMSNorm (1), Q proj (2), K proj (3), V proj (4), O proj (5), Res1 (6), RMSNorm (7), Gate proj (8), Up proj (9), SiLU (10), Elementwise Mul (11), Down proj (12), Res2 (13).
   - In M4B (16 device operations): Adds Q RoPE (1), K RoPE (2), Scaled Dot-Product Attention Core with causal mask and stable softmax (3).
5. **Memory Constrained Execution**: Under Budget B (50 KB capacity vs 164 KB weights), the runtime dynamically evicts completed weight tensors, executing all operations with zero budget violations and zero numerical corruption.
6. **Zero CPU Fallback**: All layer operations execute on Metal device kernels via `AppleSiliconDeviceBackend` (`cpu_fallback_count = 0`).

### Explicit Limitations (M4B Scope)

- **No KV Cache**: Sequence key-value caching is deferred to M4C.
- **No Token Generation**: Autoregressive token sampling loops and logits decode are deferred to M4C.
- **No Multi-Layer Model Execution**: Validates a single decoder layer end-to-end. Multi-layer pipelining is deferred to future milestones.
- **No Model Serving**: HTTP/gRPC server layers are deferred to M4D.
- **Unified Memory**: Apple Silicon shares unified memory; tensor staging moves host bytes into MLX unified memory arrays.
- **Simulation Fallback**: Non-Apple or CI environments automatically use `SimulatedDeviceBackend`.

### Interpreting Benchmark Results

- **`demand_transfers` vs `prefetch_transfers`**: Demand transfers represent execution-blocking synchronous transfers when a required tensor is missing from device memory. Prefetch transfers represent asynchronous background staging from host RAM.
- **`useful_device_prefetches` vs `unused_device_prefetches`**: Measures prefetch accuracy. In non-sequential graphs, sequential prefetching stages noise tensors (5 unused), whereas execution-aware staging achieves 80% useful prefetch efficiency.
- **`device_evictions`**: Tracks controlled eviction of unpinned, non-in-flight tensors when device capacity is reached, proving strict adherence to the hard device budget.
# local-llm-runtime
