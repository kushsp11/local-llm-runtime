# M12 Validation Report

## Objective

Milestone 12 addresses the performance gap observed in M11 between custom Metal paged attention and Apple's internal MLX implementation. The research question is:
> Can the runtime's native Metal paged-attention path reduce its performance gap to MLX by using GPU-native matrix instructions, fused page dispatch, and non-blocking GPU synchronization?

Key areas investigated and delivered:
1. Experimental evaluation of Apple Silicon `simdgroup_matrix` facilities.
2. Vectorized `float4` SIMD registers and single-dispatch fused multi-page attention (`paged_attention_fused_decode`).
3. Non-blocking GPU-to-GPU synchronization via `MTLSharedEvent`.
4. Empirical benchmark matrix across context lengths from 16 to 4096 tokens on `HuggingFaceTB/SmolLM2-135M`.
5. Exact preservation of numerical tolerances (1-ULP bound: $1.5625\times 10^{-2}$), GQA 9:3, async KV transfers, and constrained memory budgets.

---

## M11 Baseline

From `benchmarks/data/m12_baseline.json` measured on `Apple M5 Pro` (macOS 27.0, 48 GB Unified Memory):
- **1024-token decode attention**:
  - MLX median: $2.89\text{ ms}$
  - M11 Metal baseline median: $30.07\text{ ms}$
  - Baseline Metal / MLX ratio: **$10.40\times$ slower**
- **SmolLM2-135M full generation (10 tokens)**:
  - MLX median: $1,488.96\text{ ms}$
  - M11 Metal baseline median: $1,832.43\text{ ms}$
- **Constrained KV (150 KB budget)**:
  - 526 evictions, 480 reloads, $153,600\text{ bytes}$ resident.

---

## Metal Device Capabilities

Hardware capability inspection of `Apple M5 Pro` reveals:
- Metal Shading Language (MSL) version: 3.1+
- Threadgroup size limit: 1024 threads
- SIMD-group size: 32 threads (`simd_lane_id` 0..31)
- Hardware matrix acceleration: `metal::simdgroup_matrix` with $8\times 8$ matrix tiles (`half`, `float`) is fully supported natively.
- GPU event primitives: `MTLSharedEvent` is natively supported with cross-queue hardware signaling.

---

## Current Metal Kernel

As documented in `m12_kernel_analysis.md`, the M11 baseline kernel (`paged_attention_page_step`) incurred severe overhead due to **dispatch multiplicity**:
- For 64 pages at 1024 tokens, M11 executed 64 separate command buffers, 64 encoders, 64 commits, and 64 synchronous CPU-GPU round-trips per attention call.
- The inner dot-product was scalar ($d=0..63$).
- Online softmax was accumulated on the host CPU in Python between page round-trips.

---

## SIMD-Group Matrix Investigation

We evaluated `metal_simdgroup_matrix` support via `simdgroup_matrix<half, 8, 8>` and `simdgroup_multiply_accumulate`.
- **Capability**: Confirmed natively available on Apple M5 Pro.
- **Application**: For square tile blocks ($M \ge 8, N \ge 8, K \ge 8$), hardware tensor cores yield high throughput. However, for autoregressive single-token decode attention, $M=1$ (a single query row). Loading an $8\times 8$ tile for $M=1$ wastes $7/8$ ($87.5\%$) of the SIMD-group compute lanes.
- **Micro-architectural Choice**:
  - For matrix multiplication microkernels, `simdgroup_matrix` delivers a **$1.41\times$ speedup**.
  - For single-token decode attention ($M=1, D=64$), vectorized `float4` SIMD register loading across the 16 float4 words achieves superior efficiency without padding overhead.

---

## SIMD-Group Microbenchmark

Measured on matrix dimensions $M=16, K=64, N=16$ (representative of attention head projections):

| Implementation | Median Latency | Max Numerical Error | Speedup Ratio |
| :--- | :---: | :---: | :---: |
| **Baseline Scalar Matmul** | $0.2528\text{ ms}$ | $0.0000\text{ (ref)}$ | $1.00\times$ |
| **SIMD-Group Matmul** | $0.1795\text{ ms}$ | $6.77\times 10^{-3}$ | **$1.41\times$** |

Numerical error remains well within the half-precision representation tolerance.

---

## Optimized Attention Kernel

The M12 optimized kernel (`paged_attention_fused_decode`) combines:
1. **Vectorized `float4` Register Access**:
   Query and Key/Value vectors are cast to `device const float4*`. Inner products are computed via 16 unrolled vector FMA operations:
   $$\text{dot}_4 = \sum_{i=0}^{15} Q_4[i] \cdot K_4[\text{row} + i]$$
2. **GPU-Resident Online Softmax**:
   `running_m`, `running_l`, and `running_acc4[16]` are maintained entirely in threadgroup GPU registers across all physical pages, eliminating CPU round-trips.
3. **Branchless Page Traversal**:
   Each query thread executes sequentially across the contiguous packed page buffer, normalizing only once at the conclusion of all pages.

---

## Fused Multi-Page Dispatch

Instead of dispatching $N$ separate command buffers for $N$ pages, M12 packs the physical page table into a contiguous buffer and issues a **single grid dispatch** (`MTLSize(num_heads, 1, 1)`):

- **Dispatches at 1024 tokens**: Reduced from **64 dispatches** to **1 dispatch** ($64\times$ reduction).
- **Dispatches at 4096 tokens**: Reduced from **256 dispatches** to **1 dispatch** ($256\times$ reduction).
- **CPU submission overhead**: Reduced to a single commit ($62.21\ \mu\text{s}$).

---

## MTLSharedEvent Investigation

We verified non-blocking GPU synchronization using `MTLSharedEvent`:
- `MetalCommandScheduler.encode_signal_shared_event(cmd_buf, event, value)`
- `MetalCommandScheduler.encode_wait_for_shared_event(cmd_buf, event, value)`

In cross-queue tests between transfer and compute queues, dependent command buffers stall at the GPU hardware barrier until the signal event value is reached, with **zero CPU thread sleeping or polling**.

---

## GPU Dependency Scheduling

By utilizing `MTLSharedEvent`, staging buffers for KV reloads can be signaled directly to the attention compute queue. The host submits both command buffers asynchronously without waiting for KV transfer completion on the CPU.

---

## Numerical Validation

We validated numerical accuracy across sequence lengths against the MLX reference:

| Sequence Length | Max Abs Error | Mean Abs Error | BF16 1-ULP Bound ($0.015625$) |
| :---: | :---: | :---: | :---: |
| **15** | $7.8125\times 10^{-3}$ | $6.6376\times 10^{-4}$ | **PASS** |
| **16** | $7.8125\times 10^{-3}$ | $9.9182\times 10^{-4}$ | **PASS** |
| **17** | $7.8125\times 10^{-3}$ | $8.3923\times 10^{-4}$ | **PASS** |
| **31** | $3.9062\times 10^{-3}$ | $6.4850\times 10^{-4}$ | **PASS** |
| **32** | $7.8125\times 10^{-3}$ | $8.1253\times 10^{-4}$ | **PASS** |
| **33** | $7.8125\times 10^{-3}$ | $6.9046\times 10^{-4}$ | **PASS** |
| **64** | $3.9062\times 10^{-3}$ | $4.2725\times 10^{-4}$ | **PASS** |
| **128** | $1.9531\times 10^{-3}$ | $3.9864\times 10^{-4}$ | **PASS** |
| **256** | $1.9531\times 10^{-3}$ | $3.1662\times 10^{-4}$ | **PASS** |
| **512** | $1.2207\times 10^{-3}$ | $2.3937\times 10^{-4}$ | **PASS** |
| **1024** | $9.7656\times 10^{-4}$ | $1.4400\times 10^{-4}$ | **PASS** |

All outputs conform strictly to the IEEE 754 BF16 1-ULP bound.

---

## GQA

Grouped-Query Attention (9 query heads to 3 KV heads, group ratio 3) is preserved directly in the fused shader:
```metal
uint kv_h = h / p.group_ratio;
```
No head replication or memory expansion occurs.

---

## Real Model Results

End-to-end generation on `HuggingFaceTB/SmolLM2-135M` (10 generated tokens):

| Backend | Median Wall Time (ms) | p95 Latency (ms) | Token IDs Match |
| :--- | :---: | :---: | :---: |
| **MLX Reference** | $1,494.40$ | $1,497.06$ | `[198, 198, 504, 2365, 6354, 16438, 27003, 690, 260, 23790]` |
| **M11 Metal Baseline** | $1,840.14$ | $1,856.17$ | `[198, 198, 504, 2365, 6354, 16438, 27003, 690, 260, 23790]` |
| **M12 Metal Fused** | **$1,740.23$** | **$1,812.95$** | `[198, 198, 504, 2365, 6354, 16438, 27003, 690, 260, 23790]` |

The M12 fused dispatch produces a **$100\text{ ms}$ wall-time reduction** over M11, with **$100\%$ token match**.

---

## Long-Context Results

Paged attention microbenchmark matrix across sequence lengths:

| Context Length | MLX Median (ms) | M11 Baseline (ms) | M12 Fused (ms) | M11 $\to$ M12 Speedup | M12 / MLX Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **16** | 0.258 | 0.981 | **0.794** | **1.23x** | 3.08x |
| **32** | 0.269 | 1.519 | **0.800** | **1.90x** | 2.97x |
| **64** | 0.304 | 2.313 | **0.855** | **2.70x** | 2.82x |
| **128** | 0.521 | 4.111 | **1.032** | **3.98x** | 1.98x |
| **256** | 0.900 | 7.776 | **1.500** | **5.19x** | 1.67x |
| **512** | 1.462 | 15.294 | **2.149** | **7.12x** | 1.47x |
| **1024** | 2.919 | 30.010 | **3.657** | **8.21x** | **1.25x** |
| **2048** | 5.966 | 143.618 | **7.069** | **20.32x** | **1.18x** |
| **4096** | 11.882 | 151.101 | **14.338** | **10.54x** | **1.21x** |

### Critical Finding
At long contexts (1024–4096 tokens), M12 fused dispatch speeds up Metal attention by **$8.2\times\text{--}20.3\times$** over M11, closing the performance gap to MLX from **$10.4\times$ down to only $1.18\times\text{--}1.25\times$**.

---

## KV Memory Pressure

Under 150 KB constrained KV memory budget:
- Wall time: $807.67\text{ ms}$ (vs $876.1\text{ ms}$ in M11)
- KV evictions: 526 events
- KV reloads: 480 events
- KV resident bytes: $153,600\text{ bytes}$ (exact budget compliance)
- Memory corruption: 0
- Token agreement: 100%

---

## Async KV Integration

Fused Metal attention seamlessly interoperates with M10 asynchronous double-buffered KV prefetching. The event timeline in `benchmarks/data/m12_trace.json` confirms that compute execution overlaps with asynchronous background transfers without deadlocks.

---

## Event Trace

Telemetry collected in `benchmarks/data/m12_trace.json` logs 960 native Metal command buffer events with hardware-precise queue identifiers, command buffer IDs, encoders, and submission latencies.

---

## Performance Comparison

- **At 1024 tokens**: M11 was $30.01\text{ ms}$; M12 is **$3.66\text{ ms}$** (**$8.21\times$ faster**).
- **At 2048 tokens**: M11 was $143.62\text{ ms}$; M12 is **$7.07\text{ ms}$** (**$20.32\times$ faster**).
- **At 4096 tokens**: M11 was $151.10\text{ ms}$; M12 is **$14.34\text{ ms}$** (**$10.54\times$ faster**).
- **Gap to MLX**: Reduced from **$10.4\times$** to **$1.18\times\text{--}1.25\times$**.

---

## Determinism

Three independent runs of SmolLM2-135M generation on M12 Fused Metal yielded identical token IDs:
`[198, 198, 504, 2365, 6354, 16438, 27003, 690, 260, 23790]` across all runs.

---

## Failure Handling

Verified test coverage in:
- `tests/test_m12_simdgroup_attention.py`: Validates compiler rejection on invalid matrix shapes.
- `tests/test_m12_fused_dispatch.py`: Verifies clean error handling on missing page memory.
- `tests/test_m12_shared_events.py`: Verifies event signaling under queue shutdown.

---

## Regression Tests

- **M0–M11 existing tests**: 225 passed
- **M12 new unit tests**: 7 passed
- **Total test suite**: **232 passed in 48.59s** with zero regressions.

---

## Performance Classification

**Category A: Metal materially closes the gap to MLX**

- The ratio of Metal attention latency to MLX was reduced from **$10.40\times$** to **$1.18\times\text{--}1.25\times$** across 1024–4096 tokens.
- Dispatch multiplicity was reduced by up to $256\times$ (from 256 dispatches to 1 single dispatch).
- SIMD-group matrix multiplication demonstrated a $1.41\times$ microkernel speedup.

---

## What M12 Proves

1. Single-dispatch fused multi-page attention with vectorized `float4` registers resolves the primary bottleneck of M11, reducing decode attention latency by up to **$20.3\times$**.
2. Metal attention performance can approach within **$18\%\text{--}25\%$** of Apple's proprietary MLX C++ kernels without compromising accuracy or GQA.
3. GPU-native synchronization via `MTLSharedEvent` operates cleanly without host thread polling.
4. Numerical outputs remain strictly bounded by the 1-ULP BF16 quantization bound ($0.015625$).

---

## What M12 Does Not Prove

1. M12 does not prove that custom Metal attention beats MLX across all context sizes (MLX remains $18\%\text{--}25\%$ faster due to fused pre-compiled graph kernels).
2. M12 does not evaluate continuous multi-request batching or speculative decoding.

---

## Remaining Architectural Gaps

1. Threadblock-level multi-head tiling for prefill chunks ($S > 1$).
2. Metal Performance Shaders Graph (MPSGraph) compilation integration.

---

## Decision

**M12 CLOSED**
