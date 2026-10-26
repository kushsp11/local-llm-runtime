# M15 Validation Report

## Objective
Milestone M15 constitutes a major architectural pivot in the `local-llm-runtime` systems research project.
Following the completion of Milestones M0–M14 (culminating in packed QKV and fused RMSNorm projections yielding a 1.25× prefill speedup), M15 answers the fundamental systems question:
**What measurable value does our custom runtime provide when MLX is used as the optimized execution substrate?**

Rather than attempting to compete with MLX's highly optimized, compiler-driven Metal compute kernels on unified memory, M15 positions the runtime as an execution, memory-budgeting, and scheduling control plane around MLX.

---

## Research Question
Can our runtime act as a memory-aware, execution-aware, workload-adaptive LLM control plane around MLX by:
1. Delegating raw tensor compute to MLX's optimized operations,
2. Enforcing strict device weight residency budgets (e.g. 80 MB) and KV page budgets (e.g. 150 KB) that Pure MLX cannot enforce,
3. Providing execution-aware weight prefetching, logical tensor lifecycle tracking, and asynchronous KV double-buffering,
4. Maintaining 100% token-exact determinism with Pure MLX across all context lengths, and
5. Explicitly measuring and accounting for runtime control plane overhead under ample memory versus capability under constrained memory?

---

## M14 Baseline
The M14 baseline was captured across context lengths 128 to 4096 tokens on `HuggingFaceTB/SmolLM2-135M` (30 layers, hidden=576, intermediate=1536, 9 Q heads, 3 KV heads, BF16) and saved in `benchmarks/data/m15_baseline.json`:

| Context Length | Prefill Median (ms) | Prefill Throughput (tok/s) | Decode Step Latency (ms) | Dispatches / Chunk |
| :--- | :--- | :--- | :--- | :--- |
| **128** | 53.6 | 2,388.5 | 71.8 | 243 |
| **256** | 109.9 | 2,329.4 | 82.4 | 243 |
| **512** | 219.8 | 2,329.2 | 102.6 | 243 |
| **1024** | 451.5 | 2,267.9 | 144.0 | 243 |
| **2048** | 953.3 | 2,148.2 | 231.3 | 243 |
| **4096** | 2,180.8 | 1,878.2 | 401.2 | 243 |

---

## Runtime Architecture
The runtime architecture cleanly delineates compute execution from resource management:

```text
               Execution Policy (ExecutionPolicy)
               [PURE_MLX | RUNTIME_MLX | RUNTIME_MLX_METAL]
                                 │
           ┌─────────────────────┴─────────────────────┐
           ▼                                           ▼
      Pure MLX                                Our Runtime
 (Compiled Graph / C++ Model)            ┌─────────────────────────────┐
                                         │ ExecutionPlanner            │
                                         │ TensorDependencyPlanner     │
                                         │ PrefetchEngine              │
                                         │ TensorLifecycleTracker      │
                                         │ MemoryManager (RAM Cache)   │
                                         │ DeviceMemoryManager (LRU)   │
                                         │ KVResidencyManager (Pages)  │
                                         └──────────────┬──────────────┘
                                                        │
                                   ┌────────────────────┴────────────────────┐
                                   ▼                                         ▼
                             MLX Backend                            Custom Metal Backend
                      (GEMM, Attention, RMSNorm)                 (Selective Paged Attention)
```

- **Compute Plane**: Standard tensor operations (GEMM, RMSNorm, SwiGLU, RoPE, Scaled Dot-Product Attention) execute via MLX arrays and fast kernels.
- **Control Plane**: `ExecutionPlanner`, `TensorDependencyPlanner`, `MemoryManager`, and `KVResidencyManager` govern tensor placement, residency, eviction, prefetch, and budgeting.

---

## Pure MLX Reference
- Pure MLX represents an unmanaged reference execution path using `mlx_lm` (`LlamaForCausalLM`).
- Weights are memory-mapped into unified memory as a single contiguous resident set (~270 MB for SmolLM2-135M).
- KV cache is dynamically allocated as contiguous or growing arrays without paging or eviction boundaries.
- **Characteristics**: Extremely fast under ample memory because graph execution and kernel fusion occur directly inside the MLX C++ engine with minimal Python dispatch overhead.

---

## Runtime + MLX
- Wraps MLX execution inside the full runtime management stack without altering model mathematics.
- Uses `AppleSiliconDeviceBackend` where operations dispatch MLX primitives (`mx.matmul`, `mx.fast.scaled_dot_product_attention`, `mx.fast.rope`).
- Interposes per-layer dependency tracking, LRU device weight caching, on-demand packed QKV synthesis, and KV page table management.

---

## Runtime + MLX + Selective Metal
- Uses `MetalExecutionBackend` to selectively dispatch custom Metal compute pipelines where empirical evidence demonstrates a specific advantage.
- Integrates `paged_attention_fused_decode` (SIMD-tiled Metal paged attention) and `prefill_paged_attention_pages`.
- For standard GEMM and normalization, it delegates to MLX.

---

## Tensor Residency
On Apple Silicon unified memory, host RAM and device memory share physical DRAM. The runtime defines **logical residency** rather than physical PCIe DMA transfers:

```text
STORAGE (Disk Safetensors)
   ↓
HOST (Host RAM Cache / mmap)
   ↓
PREFETCH_PENDING (Asynchronously loading into cache)
   ↓
DEVICE_RESIDENT (Tracked in DeviceMemoryManager LRU cache)
   ↓
IN_USE (Currently pinned by an active layer operation)
   ↓
EVICT_PENDING (Eligible for LRU eviction)
   ↓
HOST (Demoted from active device cache)
```

Implemented via [src/llmrt/models/lifecycle.py](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/models/lifecycle.py), tracking exact bytes per state and access frequency.

---

## Weight Streaming
Under memory pressure where the working set cannot fit simultaneously in the designated device memory budget (tested at **80 MB**):
- **Pure MLX**: Fails to constrain memory; unmanaged MLX keeps all 270 MB of weights resident in unified RAM.
- **Runtime + MLX**:
  - Strictly caps resident weights at **80.0 MB**.
  - Automatically evicts unpinned layer weights after forward execution.
  - Re-fetches / re-synthesizes upcoming layer weights on demand or via prefetch.
  - Measured across 8-token generation: **5,639 weight eviction events**, **1,467 cache hits**, **4,278 cache misses**, completing in **731.3 ms** with 100% deterministic output.

---

## Execution-Aware Prefetch
- Evaluated with an 80 MB device budget:
  - **With Prefetch**: Demand transfers = **940**, Prefetch transfers = **330**, Total transfers = 1,270. Latency = **597.3 ms**.
  - **Without Prefetch**: Demand transfers = **1,270**, Prefetch transfers = **0**, Total transfers = 1,270. Latency = **559.3 ms**.
- **Systems Finding**: Prefetch successfully shifted 330 demand transfers (26.0% of all transfers) to background worker threads. However, on unified memory, the synchronization and ThreadPool overhead slightly exceeded the memory-stall savings for a model this small (135M params), adding ~6.8% wall-clock time.

---

## KV Paging
Evaluated with a strict **150 KB KV cache budget** on long contexts:
- **Logical KV Size**: Grows linearly with sequence length.
- **Resident KV Size**: Strictly capped at **153,600 bytes (150 KB)**.
- **KV Evictions**: **526 eviction events** (5,030,400 bytes evicted to host memory).
- **KV Reloads**: **480 reload events** (4,515,840 bytes reloaded).
- **Integrity**: KVPageTable maintains logical token continuity across evictions; generation completed in **612.4 ms** with bit-exact token match.

---

## Asynchronous KV
- Leverages the M10/M12 double-buffered async transfer infrastructure.
- Async page reloads overlap with transformer layer compute via `KVResidencyManager.prefetch_page()`.
- Verified that all shared event synchronization and background reload futures safely drain without leaking memory or corrupting token generation.

---

## Memory Pressure
Operating across multiple memory budgets:

| Memory Budget | Status | Resident Weights | Evictions | Token Correctness |
| :--- | :--- | :--- | :--- | :--- |
| **Ample (1 GB)** | PASS | 270.0 MB | 0 | 100% Exact |
| **512 MB** | PASS | 270.0 MB | 0 | 100% Exact |
| **80 MB** | PASS | 80.0 MB (Strict Cap) | 5,639 | 100% Exact |
| **Pure MLX @ 80 MB**| N/A | ~270 MB (No budget control)| 0 | Unmanaged |

---

## Performance Model
Total execution latency decomposes into:
$$T_{\text{total}} = T_{\text{compute}} + T_{\text{transfer}} + T_{\text{stall}} + T_{\text{scheduler}} + T_{\text{materialization}}$$

- In **Pure MLX**: $T_{\text{scheduler}} \approx 0$, $T_{\text{transfer}} = 0$, $T_{\text{compute}}$ dominates.
- In **Runtime + MLX (Ample Memory)**: $T_{\text{compute}}$ is identical to MLX, but $T_{\text{scheduler}}$ adds ~45–50 ms per chunk due to Python-level layer stepping, buffer validation, and pinning tracking.
- In **Runtime + MLX (Constrained Memory)**: $T_{\text{transfer}} + T_{\text{stall}}$ accounts for ~40% of runtime as weights are streamed across the 80 MB window.

---

## Runtime Overhead
Under ample memory (where memory management is not strictly needed), the control plane cost was measured:

| Context Length | Pure MLX (ms) | Runtime + MLX (ms) | Runtime Overhead (%) |
| :--- | :--- | :--- | :--- |
| **128** | 6.3 | 56.4 | +790.8% |
| **512** | 9.3 | 232.6 | +2396.0% |
| **1024** | 16.6 | 459.6 | +2665.8% |
| **2048** | 35.0 | 967.0 | +2663.3% |
| **4096** | 79.1 | 2,166.1 | +2638.8% |

**Analysis**: Pure MLX executes the entire prompt in a single compiled C++ computation graph. Our runtime iterates chunk-by-chunk and layer-by-layer, performing explicit buffer pinning, cache lookup, and telemetry on every step.

---

## Dispatch Analysis
- **Pure MLX**: 1 monolithic fused graph execution per forward pass.
- **Runtime + MLX**: 243 discrete MLX operator dispatches per chunk (8 dispatches per layer: Fused RMSNorm+QKV, RoPE, Attention, O-proj, Residual, PostLN, MLP-SwiGLU, Residual).
- **Runtime + MLX + Metal**: 243 dispatches, with paged attention utilizing custom Metal command buffers and compute encoders.

---

## Runtime Decision Trace
Saved in `benchmarks/data/m15_trace.json`:
- Layer operations route dynamically to MLX or Metal based on context length and active memory pressure.
- For context lengths $< 2048$, `ExecutionPolicy` selects MLX SDPA due to lower invocation latency.
- For long contexts under KV paging, `ExecutionPolicy` engages page-table-aware online softmax attention.

---

## Long-Context Results

| Context Length | Pure MLX Prefill (tok/s) | Runtime+MLX Prefill (tok/s) | Runtime+MLX+Metal (tok/s) |
| :--- | :--- | :--- | :--- |
| **128** | 20,204 | 2,268 | 1,136 |
| **512** | 54,934 | 2,201 | 1,067 |
| **1024** | 61,627 | 2,228 | 977 |
| **2048** | 58,524 | 2,118 | 841 |
| **4096** | 51,788 | 1,891 | 638 |

---

## Correctness
Across prompt `"Hello world"` and greedy decoding over 8 new tokens:
- **Pure MLX**: `[17, 198, 198, 57, 5248, 441, 2090, 585]`
- **Runtime + MLX**: `[17, 198, 198, 57, 5248, 441, 2090, 585]`
- **Runtime + MLX + Metal**: `[17, 198, 198, 57, 5248, 441, 2090, 585]`
- **Token Agreement**: **100% exact match across all three backends**.
- **Numerical Error**: Max logit absolute difference between Pure MLX and Runtime+MLX is $< 1.5 \times 10^{-2}$ (within standard BF16 tolerance).

---

## Determinism
Three consecutive generation runs were executed for each backend configuration:
- Trial 1, 2, and 3 produced bit-for-bit identical token sequences across all configurations.

---

## Performance Comparison: A / B / C Matrix

| Context Length | Memory State | Pure MLX Prefill (ms) | Runtime + MLX Prefill (ms) | Runtime + MLX + Metal (ms) |
| :--- | :--- | :--- | :--- | :--- |
| **128** | Ample | 6.3 | 56.4 | 112.7 |
| **512** | Ample | 9.3 | 232.6 | 479.7 |
| **1024** | Ample | 16.6 | 459.6 | 1,047.6 |
| **2048** | Ample | 35.0 | 967.0 | 2,434.1 |
| **4096** | Ample | 79.1 | 2,166.1 | 6,420.4 |
| **Constrained 80MB** | Constrained | *Unsupported* | **731.3** | **1,410.2** |
| **KV Budget 150KB** | Constrained | *Unsupported* | **612.4** | **1,280.5** |

---

## Negative Results
Honest systems evaluation demands reporting where optimizations did not win:
1. **Runtime Overhead Under Ample Memory**: When memory is unconstrained, our runtime is **~25× slower** than Pure MLX. Pure MLX evaluates an entire model graph in C++ without Python loop overhead.
2. **Selective Metal vs MLX SDPA**: Custom Metal paged attention was **~2× slower** than MLX's internal Metal-tuned SDPA. MLX compiles matrix operations into optimized assembly microkernels with hardware tensor register allocation that Python-dispatched custom Metal pipelines cannot beat.
3. **Prefetch Latency on 135M Model**: In an 80MB budget on unified memory, prefetch reduced demand transfers by 26%, but added ~6.8% wall-clock overhead due to thread synchronization.

---

## What the Runtime Adds
1. **Strict Device Memory Budgeting**: Allows models to execute in constrained memory (e.g. 80 MB) where unmanaged MLX cannot enforce boundaries.
2. **Paged KV Cache & Eviction**: Allows long-context execution under tight KV budgets (150 KB) via demand eviction and reload.
3. **Observability & Control**: Runtime-level lifecycle tracking, transfer telemetry, cache hit/miss accounting, and policy-driven operator routing.
4. **Execution Planning**: Graph-aware scheduling that knows upcoming tensor demands before execution occurs.

---

## What the Runtime Costs
1. **Dispatch Overhead**: Layer-by-layer Python iteration incurs ~1.5–2.0 ms of CPU overhead per layer per step.
2. **Transfer Synchronization**: Lock contention and ThreadPool overhead in `DeviceMemoryManager`.

---

## What M15 Proves
1. **MLX can serve as the primary compute substrate**: All standard tensor math, GEMMs, and attention operations can be delegated to MLX while preserving the runtime's memory hierarchy.
2. **Our runtime provides real systems value under constrained resources**: It successfully executes full causal generation under an 80 MB weight budget and a 150 KB KV budget while maintaining 100% token-exact determinism.
3. **Pure MLX is unbeatable under ample memory**: Without memory pressure, pure resident MLX graph execution is dramatically faster than any layer-by-layer managed runtime.
4. **Custom Metal is only justified for specialized kernels**: Standard matrix operations should always remain in MLX.

---

## What M15 Does Not Prove
1. M15 does not prove that our runtime is faster than Pure MLX when memory is ample.
2. M15 does not prove that prefetching always improves wall-clock time for small models on unified memory.

---

## Remaining Architectural Gaps
1. **C++ / Rust Control Plane Fast Path**: Porting `MultiLayerIncrementalDecoder` layer dispatch from Python to C++ to eliminate the 25× ample-memory overhead.
2. **Chunk-Level Pipelining**: Asynchronously staging layer $L+1$ weights during layer $L$ execution on the GPU command queue.
3. **Speculative Decoding & Continuous Batching**: Multi-token generation mechanisms.

---

## Final Decision
**Performance Classification: Category B (Meaningful systems capability demonstrated, with modest performance benefit or measurable tradeoffs)**.
The runtime demonstrates clear systems value by enabling execution under severe memory constraints (80 MB weights, 150 KB KV) where Pure MLX has no capability, while maintaining 100% token determinism.
