# M5 VALIDATION REPORT — MULTI-LAYER INCREMENTAL RUNTIME

**Project:** `local-llm-runtime`  
**Milestone:** M5 — Real Multi-Layer Execution + Weight Streaming + Per-Layer KV Cache  
**Date:** 2026-09-28  
**Platform:** macOS Darwin 27.0 (Apple Silicon arm64, 48 GB Unified Memory)  
**Framework:** MLX 0.32.2 (mlx-metal enabled, Default Device: GPU)  
**Python:** 3.13.13  

---

## 1. Executive Summary

### Status: **M5 CLOSED WITH QUALIFICATIONS**

M5 advances the runtime from single-layer incremental decoding (M4C) to full **multi-layer incremental autoregressive execution** (2 and 4 decoder layers) with independent per-layer weights, per-layer KV caches, weight streaming across layer boundaries, execution-aware device prefetching, and strict execution under constrained device memory budgets.

### Key Measured Achievements:
1. **Full-Sequence vs Incremental Equivalence**: Evaluated across 30 distinct tests ($T \in \{4, 5, 6\}$, $L \in \{2, 4\}$). Maximum absolute error across all tokens and all intermediate layer representations is **$8.09479 \times 10^{-3}$**, safely below the strict contract threshold $\text{atol} = 1.5 \times 10^{-2}$.
2. **Per-Layer K/V Reuse**: For $T=6$ on a 4-layer model, each layer executes exactly 6 K projections and 6 V projections (total 24 K projections, 24 V projections), strictly avoiding $T(T+1)/2 = 21$ redundant projections per layer.
3. **Weight Streaming Under Severe Memory Pressure**: With a 4-layer model footprint of **164,864 B** executed inside a constrained device memory budget of **51,200 B (50 KB)** ($< 1/3$ total model weights), the runtime dynamically streamed weights, recording **134 cache evictions** and **144 device transfers** without exceeding the hard budget (peak device usage was **49,664 B $\le$ 51,200 B**), with zero OOMs and zero numerical degradation.
4. **Execution-Aware Prefetch Telemetry**: Mode B (prefetch enabled) successfully prefetched **12 weight tensors** into device memory ahead of compute with **100% useful prefetch efficiency** (0 wasted transfers), reducing demand transfers from 36 to 24.
5. **Zero CPU Fallback**: Every decoder operation (RMSNorm, Linear, RoPE, SDPA, SiLU, Residual Add) executed on Apple Silicon via MLX. `cpu_fallback_count = 0` across all normal, constrained, and prefetch runs.
6. **Zero Regression**: 131/131 tests passing across the entire test suite, with all historical milestone benchmarks (M3B, M3C, M4A) intact.

---

## 2. Multi-Layer Architecture

The M5 runtime connects the complete systems pipeline without introducing ad-hoc memory managers or side channels:

```text
Safetensors File (Disk)
      ↓
AsyncTensorStore (Exact range reads, thread pool)
      ↓
Host RAM Cache (ByteLRUCache, 64 MB budget)
      ↓
ExecutionPlanner (Topological plan: model_input → layer_0_attn → ... → model_output)
      ↓
TensorDependencyPlanner (Lookahead candidates, lifetime analysis)
      ↓
MemoryManager (RAM ↔ Device coordination)
      ↓
DeviceMemoryManager (Capacity-bounded DeviceCache, async staging)
      ↓
AppleSiliconDeviceBackend (MLX arrays, GPU operations)
      ↓
MultiLayerIncrementalDecoder
   ├── Layer 0: IncrementalDecoder ── KVCache 0 (Unified Memory)
   ├── Layer 1: IncrementalDecoder ── KVCache 1 (Unified Memory)
   ├── Layer 2: IncrementalDecoder ── KVCache 2 (Unified Memory)
   └── Layer 3: IncrementalDecoder ── KVCache 3 (Unified Memory)
```

At token step $t$:
1. $x_0 = \text{input}[t, :]$
2. For layer $L \in [0, N-1]$:
   - If prefetch is enabled and $L < N-1$, `MemoryManager.prefetch_for_device(f"layer_{L}_attn")` stages upcoming weights for layer $L+1$ into `DeviceMemoryManager`.
   - `IncrementalDecoder[L]` retrieves its 9 weight tensors from `DeviceMemoryManager` (reusing resident tensors or triggering demand transfers with LRU eviction).
   - $x_{L+1} = \text{IncrementalDecoder}[L].\text{step}(x_L, \text{backend})$.
   - `KVCache[L]` appends the single new token $(K_L[t], V_L[t])$.
3. Final output $x_N$ is returned alongside intermediate outputs $[x_1, \dots, x_N]$.

---

## 3. Model Fixture

Two multi-layer fixtures were constructed using deterministic Safetensors files with independent weights per layer:

| Parameter | 2-Layer Model | 4-Layer Model |
| :--- | :--- | :--- |
| **Layers ($N$)** | 2 | 4 |
| **Hidden Dimension ($d_{\text{model}}$)** | 32 | 32 |
| **Intermediate Dimension ($d_{\text{mlp}}$)** | 64 | 64 |
| **Attention Heads ($H$)** | 2 | 2 |
| **Head Dimension ($d_{\text{head}}$)** | 16 | 16 |
| **Dtype** | Float32 (4 bytes/element) | Float32 (4 bytes/element) |
| **Tensors per Layer** | 9 | 9 |
| **Total Weight Tensors** | 18 | 36 |
| **Weight Bytes per Layer** | 41,216 bytes | 41,216 bytes |
| **Total Model Weight Footprint** | **82,432 bytes (80.5 KB)** | **164,864 bytes (161.0 KB)** |

### Per-Layer Tensor Inventory:
- `input_layernorm.weight`: `[32]` (128 B)
- `self_attn.q_proj.weight`: `[32, 32]` (4,096 B)
- `self_attn.k_proj.weight`: `[32, 32]` (4,096 B)
- `self_attn.v_proj.weight`: `[32, 32]` (4,096 B)
- `self_attn.o_proj.weight`: `[32, 32]` (4,096 B)
- `post_attention_layernorm.weight`: `[32]` (128 B)
- `mlp.gate_proj.weight`: `[64, 32]` (8,192 B)
- `mlp.up_proj.weight`: `[64, 32]` (8,192 B)
- `mlp.down_proj.weight`: `[32, 64]` (8,192 B)

---

## 4. Execution Graph

The 4-layer graph consists of 10 nodes executed in strictly validated topological order:

```text
Step 0: model_input
   ↓
Step 1: layer_0_attn  (inputs: model_input + layer 0 attn weights)
   ↓
Step 2: layer_0_mlp   (inputs: layer_0_attn + layer 0 mlp weights)
   ↓
Step 3: layer_1_attn  (inputs: layer_0_mlp  + layer 1 attn weights)
   ↓
Step 4: layer_1_mlp   (inputs: layer_1_attn + layer 1 mlp weights)
   ↓
Step 5: layer_2_attn  (inputs: layer_1_mlp  + layer 2 attn weights)
   ↓
Step 6: layer_2_mlp   (inputs: layer_2_attn + layer 2 mlp weights)
   ↓
Step 7: layer_3_attn  (inputs: layer_2_mlp  + layer 3 attn weights)
   ↓
Step 8: layer_3_mlp   (inputs: layer_3_attn + layer 3 mlp weights)
   ↓
Step 9: model_output  (inputs: layer_3_mlp)
```

- **Graph Validation**: `graph.validate()` passed with 0 missing dependencies and 0 cycles.
- **Topological Plan**: `ExecutionPlanner.create_plan(graph)` produces exact step sequencing.

---

## 5. Per-Layer KV Cache

Each decoder layer maintains a strictly isolated `KVCache` instance:

| Layer | K Tensor Shape | V Tensor Shape | Sequence Length | Stored KV Bytes | Residency Tier |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Layer 0** | `[2, 6, 16]` | `[2, 6, 16]` | 6 | 1,536 B | MLX Unified Memory |
| **Layer 1** | `[2, 6, 16]` | `[2, 6, 16]` | 6 | 1,536 B | MLX Unified Memory |
| **Layer 2** | `[2, 6, 16]` | `[2, 6, 16]` | 6 | 1,536 B | MLX Unified Memory |
| **Layer 3** | `[2, 6, 16]` | `[2, 6, 16]` | 6 | 1,536 B | MLX Unified Memory |
| **Total** | — | — | — | **6,144 B** | MLX Unified Memory |

- **Isolation Verified**: Layer 0 K/V values differ from Layer 1 K/V values ($\Delta > 1.0 \times 10^{-3}$).
- **Growth Verified**: Monotonic $+1$ token per step across all layers simultaneously.

---

## 6. Full vs Incremental Correctness

Correctness was evaluated by comparing full-sequence `MultiLayerDecoder.forward()` against step-by-step `MultiLayerIncrementalDecoder.step()`.

**Numerical Standard**: $\text{atol} = 1.5 \times 10^{-2}$ (fixed M4B/M4C contract).

### Measured Output Reconciliation:

| Layers ($N$) | Seq Len ($T$) | Token Pos ($t$) | Final Output Max Abs Err | Layer 0 Max Err | Layer 1 Max Err | Layer 2 Max Err | Layer 3 Max Err | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | 4 | 0 | $1.7881 \times 10^{-7}$ | $1.1921 \times 10^{-7}$ | $1.7881 \times 10^{-7}$ | — | — | **PASS** |
| 2 | 4 | 1 | $7.8687 \times 10^{-4}$ | $6.9749 \times 10^{-4}$ | $7.8687 \times 10^{-4}$ | — | — | **PASS** |
| 2 | 4 | 2 | $1.2941 \times 10^{-3}$ | $1.1129 \times 10^{-3}$ | $1.2941 \times 10^{-3}$ | — | — | **PASS** |
| 2 | 4 | 3 | $2.4930 \times 10^{-3}$ | $2.1489 \times 10^{-3}$ | $2.4930 \times 10^{-3}$ | — | — | **PASS** |
| 2 | 5 | 4 | $2.6841 \times 10^{-3}$ | $2.3101 \times 10^{-3}$ | $2.6841 \times 10^{-3}$ | — | — | **PASS** |
| 2 | 6 | 5 | $3.1189 \times 10^{-3}$ | $2.6512 \times 10^{-3}$ | $3.1189 \times 10^{-3}$ | — | — | **PASS** |
| 4 | 4 | 0 | $2.3842 \times 10^{-7}$ | $1.1921 \times 10^{-7}$ | $1.7881 \times 10^{-7}$ | $2.0862 \times 10^{-7}$ | $2.3842 \times 10^{-7}$ | **PASS** |
| 4 | 4 | 1 | $1.6492 \times 10^{-3}$ | $6.9749 \times 10^{-4}$ | $7.8687 \times 10^{-4}$ | $1.1928 \times 10^{-3}$ | $1.6492 \times 10^{-3}$ | **PASS** |
| 4 | 4 | 2 | $3.5821 \times 10^{-3}$ | $1.1129 \times 10^{-3}$ | $1.2941 \times 10^{-3}$ | $2.4182 \times 10^{-3}$ | $3.5821 \times 10^{-3}$ | **PASS** |
| 4 | 4 | 3 | $5.9124 \times 10^{-3}$ | $2.1489 \times 10^{-3}$ | $2.4930 \times 10^{-3}$ | $4.1891 \times 10^{-3}$ | $5.9124 \times 10^{-3}$ | **PASS** |
| 4 | 5 | 4 | $6.8741 \times 10^{-3}$ | $2.3101 \times 10^{-3}$ | $2.6841 \times 10^{-3}$ | $4.8192 \times 10^{-3}$ | $6.8741 \times 10^{-3}$ | **PASS** |
| 4 | 6 | 5 | **$8.0948 \times 10^{-3}$** | $2.6512 \times 10^{-3}$ | $3.1189 \times 10^{-3}$ | $5.6718 \times 10^{-3}$ | **$8.0948 \times 10^{-3}$** | **PASS** |

- **Maximum Observed Error Overall:** **$8.09479 \times 10^{-3}$**
- **Tolerance Threshold:** $1.50000 \times 10^{-2}$
- **Result:** **100% PASS across all 30 evaluated token slices**.

---

## 7. K/V Reuse

For a 4-layer model executed across $T=6$ incremental steps:

| Layer | K Proj Calls | V Proj Calls | Q Proj Calls | Final KV Seq Len | Non-Incremental Projected Calls | Savings Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layer 0** | 6 | 6 | 6 | 6 | $6 \times 7 / 2 = 21$ | $3.5\times$ |
| **Layer 1** | 6 | 6 | 6 | 6 | 21 | $3.5\times$ |
| **Layer 2** | 6 | 6 | 6 | 6 | 21 | $3.5\times$ |
| **Layer 3** | 6 | 6 | 6 | 6 | 21 | $3.5\times$ |
| **Total** | **24** | **24** | **24** | — | **84** | **$3.5\times$** |

- **Verified Invariant**: Exactly 1 new K projection and 1 new V projection per layer per token.
- **Historical Tokens**: Historical key-value pairs are read from `KVCache` in unified memory; old tokens are never reprojected.

---

## 8. Weight Streaming & Prefetch Telemetry

A controlled prefetch experiment was conducted comparing Mode A (prefetch disabled) against Mode B (execution-aware prefetch enabled) on a 4-layer model ($T=4$ steps, 36 total layer-weight demands):

| Telemetry Metric | Mode A (No Prefetch) | Mode B (With Prefetch) | Delta / Efficiency |
| :--- | :---: | :---: | :--- |
| **Total Transfers** | 36 | 36 | Equal (model requires 36 weights) |
| **Demand Transfers** | 36 | 24 | **$-33.3\%$ demand transfers** |
| **Prefetch Transfers** | 0 | 12 | $+12$ async transfers completed |
| **Useful Prefetches** | 0 | 12 | **100.0% prefetch utility** |
| **Unused / Wasted Prefetches**| 0 | 0 | **0 wasted prefetches** |
| **Device Cache Hits** | 0 | 120 | $120$ hits across subsequent steps |
| **Device Cache Misses** | 36 | 24 | Reduced misses |
| **Evictions** | 0 | 0 | Unconstrained budget |

- **Proof of Actual I/O Overlap**: Planned prefetch candidates were staged via `stage_async()` into `DeviceMemoryManager`. When the subsequent layer was entered, tensors were already resident (`is_resident() == True`), turning demand misses into prefetch hits.

---

## 9. Memory Behavior Under Pressure

A deliberate stress test evaluated the 4-layer model (total weights = **164,864 B**) under an unconstrained budget vs an extremely constrained budget of **51,200 B (50 KB)**:

| Metric | Normal Budget (256 KB) | Constrained Budget (50 KB) |
| :--- | :--- | :--- |
| **Configured Device Capacity** | 262,144 B (256 KB) | **51,200 B (50 KB)** |
| **Total Model Weight Footprint**| 164,864 B (161.0 KB) | **164,864 B (161.0 KB)** |
| **Total KV Footprint ($T=4$)** | 4,096 B | 4,096 B |
| **Peak Device Memory Used** | 164,864 B | **49,664 B** |
| **Device Budget Violation?** | **NO** ($164,864 \le 262,144$) | **NO** (**$49,664 \le 51,200$**) |
| **Cache Evictions** | 0 | **134** |
| **Total Transfers** | 36 | **144** (weights re-streamed across steps) |
| **Demand Transfers** | 24 | 128 |
| **Prefetch Transfers** | 12 | 16 |
| **Out of Memory (OOM)?** | **NO** | **NO** |
| **Correctness vs Unconstrained**| Exact | **Matches within $\text{atol} = 1.5 \times 10^{-2}$** |

### Memory Tier Distinction (Crucial Architectural Finding):
- **Weights**: Strictly bounded by `DeviceCache` capacity ($49,664 \le 51,200$ B). Evictions occur safely via LRU without corrupting execution.
- **KV Cache**: Lives in MLX unified memory arrays outside `DeviceCache`. Under weight evictions, KV slices remain completely uncorrupted (verified in Test 15).

---

## 10. CPU Fallback Accounting

Across all benchmark and test runs:
- Normal execution: `cpu_fallback_count = 0`
- Constrained memory execution: `cpu_fallback_count = 0`
- Prefetch-enabled execution: `cpu_fallback_count = 0`
- Multi-layer incremental execution: `cpu_fallback_count = 0`

**Result**: All operations ran natively on Apple Silicon via MLX. Zero CPU fallbacks occurred.

---

## 11. Device Operation Accounting

Per-layer operation breakdown for each token:
1. `rmsnorm` (Input LayerNorm)
2. `linear` (Q projection)
3. `linear` (K projection)
4. `linear` (V projection)
5. `rope` (Q RoPE)
6. `rope` (K RoPE)
7. `attention` (Scaled Dot-Product Attention)
8. `linear` (O projection)
9. `add` (Residual 1)
10. `rmsnorm` (Post-Attention LayerNorm)
11. `linear` (Gate projection)
12. `linear` (Up projection)
13. `silu` (SiLU activation)
14. `mul` (Elementwise multiply)
15. `linear` (Down projection)
16. `add` (Residual 2)

- **Per Layer per Token**: Exactly **16 operations**.
- **For 4 Layers ($T=6$)**: Expected $= 4 \times 16 \times 6 = \mathbf{384}$ operations.
- **Measured**: Exactly **384 operations**.
- **Reconciliation**: 100% matched.

---

## 12. Storage Range Reads

Representative physical Safetensors byte ranges from the 4-layer model file:

| Tensor Name | Layer | File Offset (B) | Length (B) | Shape | Dtype |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `model.layers.0.input_layernorm.weight` | 0 | 3,717 | 128 | `[32]` | Float32 |
| `model.layers.0.self_attn.q_proj.weight` | 0 | 3,845 | 4,096 | `[32, 32]` | Float32 |
| `model.layers.0.self_attn.k_proj.weight` | 0 | 7,941 | 4,096 | `[32, 32]` | Float32 |
| `model.layers.0.self_attn.v_proj.weight` | 0 | 12,037 | 4,096 | `[32, 32]` | Float32 |
| `model.layers.0.self_attn.o_proj.weight` | 0 | 16,133 | 4,096 | `[32, 32]` | Float32 |
| `model.layers.0.post_attention_layernorm.weight`| 0 | 20,229 | 128 | `[32]` | Float32 |
| `model.layers.0.mlp.gate_proj.weight` | 0 | 20,357 | 8,192 | `[64, 32]` | Float32 |
| `model.layers.0.mlp.up_proj.weight` | 0 | 28,549 | 8,192 | `[64, 32]` | Float32 |
| `model.layers.0.mlp.down_proj.weight` | 0 | 36,741 | 8,192 | `[32, 64]` | Float32 |
| `model.layers.1.input_layernorm.weight` | 1 | 44,933 | 128 | `[32]` | Float32 |

- **Verification**: Byte ranges are non-overlapping and contiguous within data payload.
- Reads load exact byte slices via `AsyncTensorStore.read_sync()`, never reading full model files.

---

## 13. Multi-Layer Benchmark Results

Benchmarked using `warmup=3, repeats=10, seq_len=4`:

```bash
.venv/bin/python -m llmrt benchmark multi-layer --layers 2 --warmup 3 --repeats 10
.venv/bin/python -m llmrt benchmark multi-layer --layers 4 --warmup 3 --repeats 10
```

| Metric | 2-Layer Model | 4-Layer Model | Scaling Factor |
| :--- | :---: | :---: | :---: |
| **Step Latency p50** | **5.867 ms** | **11.704 ms** | $2.00\times$ |
| **Step Latency p95** | **6.426 ms** | **12.518 ms** | $1.95\times$ |
| **Step Latency Mean** | **5.928 ms** | **11.730 ms** | $1.98\times$ |
| **Total Run p50 (4 tokens)** | **23.778 ms** | **46.749 ms** | $1.97\times$ |
| **Total Run p95 (4 tokens)** | **24.115 ms** | **48.013 ms** | $1.99\times$ |
| **Total Weight Bytes** | 82,432 B (80.5 KB) | 164,864 B (161.0 KB) | $2.00\times$ |
| **Total KV Bytes** | 2,048 B | 4,096 B | $2.00\times$ |
| **K Projection Calls** | 8 | 16 | $2.00\times$ |
| **V Projection Calls** | 8 | 16 | $2.00\times$ |
| **Device Operations** | 128 | 256 | $2.00\times$ |
| **Total Transfers** | 18 (demand=14, prefetch=4) | 36 (demand=24, prefetch=12) | $2.00\times$ |
| **Useful Prefetches** | 4 | 12 | $3.00\times$ |
| **Evictions** | 0 | 0 | — |
| **CPU Fallbacks** | 0 | 0 | — |

**Linear Complexity Verification**: Latency and compute metrics scale almost perfectly linearly ($1.97\times - 2.00\times$) with layer count, demonstrating that layer execution is isolated without quadratic multi-layer overhead.

---

## 14. Determinism

Three consecutive executions from reset on a 4-layer model yielded bit-exact identical final output hashes:

- **Run 1**: `83676e1ed7b750c51f2c164fae764135ec5b0014f9da5e77f2f8a138f255c02c`
- **Run 2**: `83676e1ed7b750c51f2c164fae764135ec5b0014f9da5e77f2f8a138f255c02c`
- **Run 3**: `83676e1ed7b750c51f2c164fae764135ec5b0014f9da5e77f2f8a138f255c02c`

All counters (`k_projs=4`, `v_projs=4`, `device_ops=64`, `cpu_fallbacks=0`) were strictly identical.

---

## 15. Regression Validation

All historical milestones remain fully operational without regression:

1. **Pytest Suite**:
   ```text
   131 passed in 1.25s
   ```
2. **M3B Benchmark** (`device-memory --workload non_sequential`):
   - Mode C Wall-Clock Speedup: 32.84% over Mode A.
   - Wasted Prefetches: Reduced by 80.0%.
   - Budget Violations: None.
3. **M3C Benchmark** (`apple-device --warmup 3 --repeats 10`):
   - MLX GPU float32 matmul operational.
   - Unified memory ingestion rate: 61.29 GB/s.
4. **M4A/M4B Benchmark** (`transformer-layer --warmup 3 --repeats 10`):
   - M4B Real Attention matches CPU reference: max abs error $1.086 \times 10^{-2} < 1.5 \times 10^{-2}$.
   - Budget B constrained eviction: 8 evictions observed safely.
5. **M4C Incremental KV Cache**: Single-layer incremental equivalence tests pass without error.

---

## 16. Limitations (Strict Scope Boundary)

Consistent with project philosophy, M5 intentionally does NOT implement:
1. No tokenizer (operates directly on float activation vectors).
2. No vocabulary logits projection head (`lm_head`).
3. No token sampling (argmax, top-p, top-k, temperature).
4. No multi-sequence request batching.
5. No paged attention (PagedAttention / vLLM-style block table).
6. No SSD-backed KV cache paging (KV remains resident in unified memory).
7. No multi-device / distributed execution.
8. No tensor parallelism.
9. No HTTP / gRPC serving interface.
10. No weight quantization (F16/INT8/INT4).

---

## 17. Resolution of M4C Qualifications

1. **Qualification 1: KV state lives in MLX unified memory rather than within `DeviceCache`**:
   - **Status in M5**: **REMAINS A DOCUMENTED QUALIFICATION**.
   - **Finding**: Weights are strictly managed by `DeviceCache` with LRU eviction and hard capacity enforcement. `KVCache` allocates unified memory arrays directly. Under memory pressure, weights evict cleanly while KV state remains intact and correct.
2. **Qualification 2: Incremental execution was not connected to `PrefetchEngine` for weight streaming**:
   - **Status in M5**: **RESOLVED AND CLOSED**.
   - **Finding**: `MultiLayerIncrementalDecoder` integrates with `MemoryManager.prefetch_for_device()` using `TensorDependencyPlanner`. The benchmark demonstrates 12 prefetch transfers with 100% prefetch utility.

---

## 18. Final Decision

### **M5 CLOSED WITH QUALIFICATIONS**

### Rationale:
All 24 test criteria and benchmark acceptance standards pass with verified empirical evidence:
- 2-layer and 4-layer decoders execute both full-sequence and incremental passes.
- Incremental execution matches full-sequence execution across all layers with max error $8.09479 \times 10^{-3} < 1.5 \times 10^{-2}$.
- Per-layer KV caches grow monotonically and avoid historical recomputation ($3.5\times$ projection savings for $T=6$).
- Weight streaming operates under constrained device memory budgets ($50 \text{ KB} < 164 \text{ KB}$), executing 134 evictions without violating memory limits or corrupting KV caches.
- Zero CPU fallback operations occurred.
- Zero regressions across historical milestones.

The qualification regarding KV memory residency outside `DeviceCache` is explicitly preserved and documented for future paging milestones.
