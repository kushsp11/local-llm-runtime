# M16 Validation Report: Control-Plane Fast Path & Execution Segments

## 1. M15 Baseline (Locked)
The M15 baseline was frozen in `benchmarks/data/m15_baseline_locked.json` on Apple M5 Pro (16-core GPU, unified memory, Darwin 27.0):

| Context Length | Pure MLX Prefill (ms) | Pure MLX tok/s | Runtime+MLX Ref (ms) | Runtime Ref tok/s | Decode Step Latency (ms) | Dispatches / Chunk |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **128** | 6.3 | 20,204 | 56.4 | 2,268 | 75.4 | 243 |
| **512** | 9.3 | 54,934 | 232.6 | 2,201 | 108.7 | 243 |
| **1024** | 16.6 | 61,627 | 459.6 | 2,228 | 146.0 | 243 |
| **2048** | 35.0 | 58,524 | 967.0 | 2,118 | 236.7 | 243 |
| **4096** | 79.1 | 51,788 | 2,166.1 | 1,891 | 414.9 | 243 |

---

## 2. Overhead Decomposition
The root causes of the runtime penalty were instrumented into explicit timing components and saved in `benchmarks/data/m16_overhead_breakdown.json`:

$$T_{\text{total}} = T_{\text{compute}} + T_{\text{control}} + T_{\text{residency}} + T_{\text{materialization}} + T_{\text{validation}}$$

- **$T_{\text{validation}}$**: $0.0003\text{ ms}$ ($< 0.01\%$) — bounds checking and shape validation.
- **$T_{\text{materialization}}$**: $0.166\text{ ms}$ ($0.28\%$) — embedding table extraction and buffer wrapping.
- **$T_{\text{residency}}$**: $0.481\text{ ms}$ ($0.82\%$) — weight buffer retrieval, LRU cache touches, and buffer pinning.
- **$T_{\text{python\_control}}$**: $0.002\text{ ms}$ ($< 0.01\%$) — Python interpreter loop stepping and method call overhead.
- **$T_{\text{compute}}$**: $57.84\text{ ms}$ ($98.86\%$) — **Fragmented operator evaluation**.

**Key Empirical Discovery**: The 9×–25× penalty was not caused by Python interpreter mechanics. Rather, dispatching 8 separate MLX operations per layer (240 per chunk) caused intermediate activations to be materialized back and forth to unified DRAM, completely preventing MLX from performing cross-kernel graph fusion.

---

## 3. Segmented Runtime Architecture
The runtime introduces the `ExecutionSegment` abstraction ([src/llmrt/execution/segment.py](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/execution/segment.py)):
- **Runtime Control Plane**: Retains ownership of WHAT must be resident in memory, WHAT must be prefetched, WHAT KV pages exist in the logical page table, and WHEN evictions occur.
- **ExecutionSegment**: Wraps the complete intra-layer computation into a compiled MLX functional block:
  $$\text{RMSNorm} \to \text{Packed QKV} \to \text{RoPE} \to \text{Causal Attention} \to \text{O-proj} \to \text{Residual} \to \text{PostLN} \to \text{SwiGLU} \to \text{Residual}$$
- Compiles the entire block via `mx.compile`, allowing MLX's compiler to fuse kernels and maintain intermediate activations in GPU registers.

---

## 4. Compile Behavior & Cache Reuse
- **Compile Latency**: Initial compilation of the layer segment requires ~193 ms on first execution.
- **Cache Reuse**: The compiled graph is shared across all 30 layers (`SegmentTelemetry.cache_hit = True`). Layers 1 through 29 reuse the identical compiled pipeline.
- **Steady-State Latency**: Drops from 1.98 ms/layer (reference) to **0.46 ms/layer (segmented)** — a **$4.3\times$ intra-layer speedup**.

---

## 5. Ample-Memory Four-Way Benchmark Matrix

Empirical measurements gathered across all context lengths under ample unified memory:

| Context | Pure MLX (ms) | Pure MLX tok/s | Runtime Ref (ms) | Runtime Ref tok/s | Runtime Seg (ms) | Runtime Seg tok/s | Speedup vs Ref | Ratio to Pure |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **128** | 7.1 | 17,998 | 54.8 | 2,337 | **20.7** | **6,173** | **2.64×** | **2.92×** |
| **512** | 9.1 | 56,368 | 221.3 | 2,313 | **113.6** | **4,508** | **1.95×** | **12.51×** |
| **1024** | 16.6 | 61,650 | 459.6 | 2,228 | **249.2** | **4,109** | **1.84×** | **15.00×** |
| **2048** | 35.1 | 58,357 | 982.3 | 2,085 | **568.4** | **3,603** | **1.73×** | **16.20×** |
| **4096** | 79.0 | 51,829 | 2,095.9 | 1,954 | **1,409.6** | **2,906** | **1.49×** | **17.84×** |

- **Decoding Step Latency**:
  - Reference mode: **71.7 ms $\to$ 398.2 ms**
  - Segmented mode: **22.9 ms $\to$ 44.5 ms** ($3.13\times\text{--}8.95\times$ decode speedup!)

---

## 6. Constrained-Memory Benchmark (80 MB Weights / 150 KB KV)
Under strict memory pressure where Pure MLX has no capability to enforce boundaries:
- **Reference Runtime Latency**: 731.3 ms
- **Segmented Runtime Latency**: **370.0 ms** (**$1.98\times$ faster under memory pressure!**)
- **Resident Weights**: Capped strictly at 80.0 MB (2,036 eviction events).
- **KV Resident**: Capped strictly at 153,600 bytes (150 KB).
- **Correctness**: Generated identical deterministic token IDs without memory corruption or buffer leaks.

---

## 7. Correctness & Determinism
- **Token Verification**: Evaluated on prompt `"Hello world"` over 8 generated tokens:
  - Pure MLX: `[17, 198, 198, 57, 5248, 441, 2090, 585]`
  - Reference Runtime: `[17, 198, 198, 57, 5248, 441, 2090, 585]`
  - Segmented Runtime: `[17, 198, 198, 57, 5248, 441, 2090, 585]`
- **Token Agreement**: **100% bit-exact across all modes and backends**.
- **Determinism**: 3 consecutive runs per configuration yielded 0 divergence.

---

## 8. Memory Accounting
- Unified process memory: ~295 MB peak in ample mode.
- Strict 80 MB device weight budget enforced dynamically through `DeviceMemoryManager`.
- 150 KB KV cache budget enforced through `KVResidencyManager` and `KVPageTable`.

---

## 9. Regression Status
- Pre-M16 tests: 264 passed.
- M16 tests: 5 passed.
- **Total test suite: 269 passed, 0 failures, 0 regressions in 20.74s**.

---

## 10. Limitations & Negative Results
1. **Dynamic KV Shapes**: While intra-layer compute compiles cleanly, `mx.compile` requires careful tensor reshaping so that increasing KV length does not trigger full graph recompilation.
2. **Gap to Pure MLX**: While 128-token prefill reached **2.92× Pure MLX** (down from 9×), longer contexts remain 12×–17× slower than Pure MLX because Pure MLX compiles the entire 30-layer forward pass into a single C++ execution graph.

---

## 11. Final Classification
**Performance Classification: Category B (Meaningful reduction in overhead, with modest performance benefit or measurable tradeoffs)**.
Segmented execution achieves a **1.5×–2.64× prefill speedup** and a **3.1×–9.0× decode speedup**, closing the gap to Pure MLX at S=128 to **2.92×** (down from ~9×), and delivering a **1.98× speedup under severe 80MB/150KB memory pressure** with 100% bit-exact token determinism.
