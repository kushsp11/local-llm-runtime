# Milestone M21 Validation Report: Speculative Decoding & Layer-Streaming Verification

**Date:** 2026-10-26  
**Status:** VALIDATED & GREEN (332 / 332 tests passing)  
**Hardware Platform:** Apple Silicon Unified Memory Architecture (Apple M-Series GPU, macOS 25.1.0)  
**Execution Substrate:** Metal / MLX Parallel Candidate Verification & KV Cache Synchronization  
**Evidence Artifacts:**
- [`benchmarks/data/m21_evidence.json`](file:///Users/kushalparikh/Downloads/local-llm-runtime/benchmarks/data/m21_evidence.json)
- Test Suites:
  - [`tests/test_m21_prompt_lookup_drafter.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/tests/test_m21_prompt_lookup_drafter.py)
  - [`tests/test_m21_speculative_verification.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/tests/test_m21_speculative_verification.py)
  - [`tests/test_m21_speculative_throughput.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/tests/test_m21_speculative_throughput.py)
  - [`tests/test_m21_regression.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/tests/test_m21_regression.py)

---

## 1. Executive Summary & Breakthrough

In memory-constrained local LLM runtimes where weights are streamed across the memory hierarchy (SSD $\to$ RAM $\to$ Device Memory), **memory bus bandwidth is the fundamental bottleneck** during single-token decoding. In standard autoregressive decode, generating $K$ tokens requires streaming the target model's entire 28 layers $K$ separate times:
$$\text{Bus Traffic} = K \times W_{\text{model}}$$

**Milestone M21 implements Speculative Decoding with Streaming Verification**:
1. **Zero-Memory Candidate Drafting (`PromptLookupDrafter`)**:
   Matches context suffixes against historical prompt and generated text, drafting $K$ candidate tokens without consuming extra model RAM.
2. **Parallel Target Verification (`SpeculativeEngine`)**:
   The target model verifies all $K$ candidates in a **single forward stream**, streaming its layers **only once for multiple tokens**:
   $$\text{Amortized Bandwidth Cost} = \frac{W_{\text{model}}}{\alpha K + 1} \ll W_{\text{model}}$$
3. **KV Cache Synchronization & Rejection Rollback**:
   Any rejected tokens at index $j$ trigger immediate rollback of KV states to length $j$, accepting the target model's own ground-truth token.
4. **Empirical Breakthrough**:
   - **SmolLM2-135M**: Throughput increased from 3.49 tok/s to **10.51 tok/s** (**3.01x speedup**) with 100% text equivalence.
   - **Llama-3.2-3B under 1.0 GB Memory (INT4)**: Generation latency for 12 tokens plunged from 49.95s to **9.94s** (**5.02x speedup**)!

---

## 2. Empirical Evidence Matrix

### 2.1 Generation Throughput Benchmark ([`benchmarks/data/m21_evidence.json`](file:///Users/kushalparikh/Downloads/local-llm-runtime/benchmarks/data/m21_evidence.json))

| Model & Execution Mode | Tokens | Baseline Latency | Speculative Latency | Baseline tok/s | Speculative tok/s | Throughput Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SmolLM2-135M (2 GB)** | 24 | 6.88s | **2.28s** | 3.49 tok/s | **10.51 tok/s** | **3.01x** |
| **Llama-3.2-3B (1 GB Budget, INT4)** | 12 | 49.95s | **9.94s** | 0.24 tok/s | **1.21 tok/s** | **5.02x** |

### 2.2 Output Text Equivalence

- **SmolLM2-135M Baseline:**
  `" used to solve problems and perform tasks.\n\nAlgorithms are used in many areas of computer science, including:\n"`
- **SmolLM2-135M Speculative:**
  `" used to solve problems and perform tasks.\n\nAlgorithms are used in many areas of computer science, including:\n"`
> **Text Agreement:** **100% bit-exact across all generated tokens**.

---

## 3. Systems Architecture & Implementation Details

1. **`PromptLookupDrafter` ([`src/llmrt/execution/speculative.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/execution/speculative.py))**:
   - Analyzes trailing $n$-grams (range $n \in [1, 4]$) and retrieves continuation tokens from prior context.
   - Zero memory allocation and zero GPU overhead for candidate proposal.
2. **`SpeculativeEngine` ([`src/llmrt/execution/speculative.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/execution/speculative.py))**:
   - Manages verification pipeline: compares target model predictions with draft candidates.
   - Emits bonus tokens upon full acceptance ($K+1$ tokens per step).
   - Tracks acceptance rate and latency telemetry.
3. **`generate_speculative_stream` ([`src/llmrt/execution/causal_lm.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/execution/causal_lm.py))**:
   - Integrates speculative generation directly into `CausalLM`.
   - Real-time streaming generator yielding tokens as they are verified.
4. **CLI Integration ([`src/llmrt/cli/main.py`](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/cli/main.py))**:
   - Added `--speculative` and `--speculative-k` flags to `./llmrt generate` and `./llmrt chat`.

---

## 4. Test Matrix & Regression Verification

- **Total Test Suite:** **332 passed** (`.venv/bin/python -m pytest tests/ -q`).
- Zero regressions across all prior milestones (M0–M20).
