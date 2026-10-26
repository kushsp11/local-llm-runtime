# Milestone M20 Validation Report: Sparse Mixture-of-Experts (MoE) & Expert Streaming

**Date:** 2026-10-26  
**Status:** VALIDATED & GREEN (325 / 325 tests passing)  
**Hardware Platform:** Apple Silicon Unified Memory Architecture (Apple M-Series GPU, macOS 25.1.0)  
**Execution Substrate:** Metal / MLX Sparse Routing & Mixed-Precision SIMD  
**Evidence Artifacts:**
- [`benchmarks/data/m20_evidence.json`](file:///Users/kushalparikh/Downloads/local-llm-runtime/benchmarks/data/m20_evidence.json)
- Test Suites:
  - [`tests/test_m20_moe_routing.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/tests/test_m20_moe_routing.py)
  - [`tests/test_m20_expert_streaming.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/tests/test_m20_expert_streaming.py)
  - [`tests/test_m20_memory_reduction.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/tests/test_m20_memory_reduction.py)
  - [`tests/test_m20_quantized_moe.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/tests/test_m20_quantized_moe.py)
  - [`tests/test_m20_regression.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/tests/test_m20_regression.py)

---

## 1. Executive Summary & Architectural Breakthrough

In dense transformer architectures (Milestones M0–M19), the entire Feed-Forward Network (FFN) of every layer must be resident or streamed monolithically. For a 3B model, the MLP represents ~75% of layer parameters (~150 MB); for large models (e.g. Mixtral 8x7B, DeepSeek MoE), a single layer's dense FFN exceeds 3 GB, creating severe memory bus bottlenecks.

**Milestone M20 implements Sparse Mixture-of-Experts (MoE) Architecture & Demand-Paged Expert Streaming (inspired by the Colibrì paradigm)**:
1. **Resident Gating Router**: A lightweight router matrix ($W_{\text{gate}} \in \mathbb{R}^{E \times D}$, ~32 KB) remains resident in GPU memory and evaluates routing logits in **455.24 microseconds per token**.
2. **Fine-Grained Expert Slicing**: Rather than loading all $E$ experts, each expert slice ($W_{\text{gate}, e}, W_{\text{up}, e}, W_{\text{down}, e}$) is managed independently in a dedicated `MoEExpertCache`.
3. **Demand-Paged Streaming**: Only the **top-$k$ selected experts** (e.g. $k=2$ out of $E=8$) are transferred across the bus during a token step. Unselected experts ($E-k=6$) remain in host storage with zero bus transfer.
4. **Compound Quantization Gain**: When combined with Milestone M19 (INT4 quantization), expert footprints drop by an additional 3.56x, delivering a **14.22x total memory bandwidth reduction** compared to monolithic dense FP16 execution.

---

## 2. Empirical Evidence Matrix

### 2.1 Physical Memory Bus Traffic Comparison ($D=2048, I=5632, E=8, k=2$)

| Architecture | Parameters Active / Layer | Physical Footprint / Layer | Bus Traffic Reduction vs Dense FP16 | Total Savings Ratio |
| :--- | :--- | :--- | :--- | :--- |
| **Monolithic Dense FP16 FFN** | 276.8M params | 528.00 MiB | Baseline (0%) | 1.00x |
| **Monolithic Dense INT4 FFN** | 276.8M params | 148.40 MiB | 71.9% reduction | 3.56x |
| **Sparse MoE (FP16, top-2/8)** | **69.2M params** | **132.00 MiB** | **75.0% reduction** | **4.00x** |
| **Quantized Sparse MoE (INT4, top-2/8)**| **69.2M params** | **37.10 MiB** | **93.0% reduction** | **14.22x** |

> **Key Takeaway:** Evaluating only top-2 out of 8 experts in INT4 reduces physical memory bandwidth demand from **528 MB down to 37.1 MB** per layer, enabling high-capacity MoE execution on memory-constrained devices.

### 2.2 Router Performance & Telemetry

| Metric | Measured Value | Validation Status |
| :--- | :--- | :--- |
| **Router Matrix Shape** | `[8, 2048]` (32.8 KB) | PASSED |
| **Router Execution Latency** | **455.24 $\mu$s** / token | PASSED (< 1 ms requirement) |
| **Top-$k$ Weight Normalization** | Softmax sum = **1.0000** | PASSED |
| **Expert Cache Hit Rate (20 tokens)**| **95.0%** | PASSED |
| **Bus Bandwidth Reduction** | **75.0%** (exact) | PASSED |

---

## 3. Systems Architecture & Implementation Details

1. **`MoEConfig` & `MoERouter` ([`src/llmrt/models/moe.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/models/moe.py))**:
   - Evaluates router logits via $H_{\text{gate}} = x_{\text{norm}} \cdot W_{\text{gate}}^T$.
   - Performs deterministic top-$k$ selection and softmax normalization over top-$k$ scores.
2. **`ExpertSlice` & `SparseMoEBlock` ([`src/llmrt/models/moe.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/models/moe.py))**:
   - Evaluates SwiGLU forward pass for individual expert slices:
     $$\text{out} = (\text{SiLU}(x \cdot W_{\text{gate}}^T) \odot (x \cdot W_{\text{up}}^T)) \cdot W_{\text{down}}^T$$
   - Supports mixed-precision where individual experts can be dense FP16 or INT4 `QuantizedWeight`.
   - Weighted accumulation across top-$k$ active experts.
3. **`MoEExpertCache` ([`src/llmrt/execution/moe_scheduler.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/execution/moe_scheduler.py))**:
   - Specialized LRU memory manager bounding resident expert memory.
   - Pinned expert handles during token computation to prevent mid-step eviction.
   - Dynamic telemetry tracking `cache_hits`, `cache_misses`, `bytes_streamed`, and `bandwidth_saved_bytes`.
4. **Synthetic Fixture Generator ([`src/llmrt/models/moe_fixture.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/models/moe_fixture.py))**:
   - Generates deterministic Mixtral-style safetensors weights and configuration for integration testing.

---

## 4. Test Matrix & Regression Verification

- **Total Test Suite:** **325 passed** (`.venv/bin/python -m pytest tests/ -q`).
- Zero regressions across all prior milestones (M0–M19).
