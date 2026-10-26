# M16 Runtime Overhead Analysis: Decomposing the Python Control-Plane Penalty

## 1. Executive Summary
In Milestone M15, empirical benchmarking revealed that while Pure MLX processed a 128-token prefill in **6.3 ms**, our reference runtime required **56.4 ms** (~9× slower at S=128, and ~25× slower at longer contexts).
Milestone M16 performed high-resolution profiling to isolate the root causes of this penalty and determine how much overhead stems from:
1. Python function dispatch and dictionary lookup overhead,
2. Weight buffer staging, caching, and pinning logic in `DeviceMemoryManager`,
3. Disjoint operator evaluation preventing MLX graph compiler fusion.

---

## 2. Experimental Breakdown
Profiling a 128-token prefill chunk across 30 transformer layers under reference runtime execution yields the following decomposition:

| Component | Description | Measured Latency (ms) | Share of Total (%) |
| :--- | :--- | :--- | :--- |
| **$T_{\text{validation}}$** | Prompt bounds, token ID validation, vocabulary bounds | 0.0003 ms | < 0.01% |
| **$T_{\text{materialization}}$** | Token embedding matrix lookup & device buffer wrapping | 0.166 ms | 0.28% |
| **$T_{\text{residency}}$** | Weight buffer retrieval, LRU cache touch, buffer pinning/unpinning (7 weights × 30 layers) | 0.481 ms | 0.82% |
| **$T_{\text{python\_control}}$** | Per-layer loop overhead, branch selection, KVCache object checks | 0.002 ms | < 0.01% |
| **$T_{\text{compute}}$** | Disjoint operator execution: Fused QKV, RoPE, SDPA, O-proj, Residuals, PostLN, SwiGLU | 57.84 ms | 98.86% |
| **$T_{\text{total}}$** | **Total Reference Runtime Prefill Latency** | **58.51 ms** | **100.0%** |

---

## 3. The Core Discovery: "Compute" Was Fragmented
Crucially, the profiling proves that Python interpreter overhead itself (variable lookups, function calls, loop stepping) accounts for less than 1% of runtime latency.

Instead, the **9×–25× slowdown was caused by operator fragmentation**:
- In reference mode, each layer dispatched **8 separate MLX operations** back to Python:
  1. `fused_rmsnorm_qkv`
  2. Output tensor slicing into $Q, K, V$
  3. `mx.fast.rope` for $Q$ and $K$
  4. `paged_attention` (SDPA)
  5. `linear` ($O$ projection)
  6. `vector_add` (Residual 1)
  7. `rmsnorm` (Post-attention layernorm)
  8. `fused_mlp` (SwiGLU) + `vector_add` (Residual 2)
- Each individual operation created a Python `DeviceBuffer` object, called `mx.eval()`, and synchronized with the Python runtime.
- **The Consequence**: MLX was completely blocked from performing cross-operator kernel fusion. The GPU was forced to execute 240 separate compute dispatches per chunk, repeatedly reading and writing intermediate activations back to unified DRAM.

---

## 4. The Solution: `ExecutionSegment`
By introducing [src/llmrt/execution/segment.py](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/execution/segment.py), the runtime preserves its ownership of scheduling, weight residency, prefetching, and KV paging while grouping the entire layer forward pass into a single compiled MLX segment:
- The segment executes: $\text{RMSNorm} \to \text{Packed QKV} \to \text{RoPE} \to \text{SDPA} \to \text{O-proj} \to \text{Residual} \to \text{PostLN} \to \text{SwiGLU} \to \text{Residual}$.
- MLX compiles this functional graph into a fused GPU execution stream with intermediate activations kept in high-speed GPU registers/cache.
- **Measured Result**:
  - Reference layer execution: **1.98 ms per layer**
  - Segmented layer execution: **0.46 ms per layer** ($4.3\times$ speedup)
  - 128-token prefill latency: Drops from **56.4 ms $\to$ 20.9 ms**!
  - 10-token decode latency: Drops from **75.8 ms/token $\to$ 18.5 ms/token** ($4.09\times$ speedup)!
