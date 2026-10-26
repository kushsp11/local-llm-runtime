# M13 MPSGraph & Graph Fusion Investigation

## 1. Overview & Objective

Milestone M13 investigates whether Apple's **MetalPerformanceShadersGraph (MPSGraph)** or general computation graph compilation can provide useful graph fusion, reduced host dispatch overhead, and accelerated execution for the `local-llm-runtime` prefill path without violating memory management, KV paging, or backend abstractions.

---

## 2. Framework Architecture & Integration Feasibility

MPSGraph is Apple's high-level computation graph framework on top of Metal and Metal Performance Shaders (MPS).
* **Framework Location**: `/System/Library/Frameworks/MetalPerformanceShadersGraph.framework`
* **Objective-C Symbols**: Loaded and verified via dynamic loader (`ctypes.cdll.LoadLibrary`).
* **Supported Operations**:
  - Full matrix multiplications (`matrixMultiplicationWithPrimaryTensor`)
  - Reductions & normalization (`meanOfTensor`, `varianceOfTensor`)
  - Elementwise activations (GELU, SiLU, Sigmoid, ReLU)
  - Memory layouts: Contiguous row-major and column-major tensors (`MPSGraphTensorData`).

### Dynamic-Shape & Paged Memory Limitations
1. **Dynamic Chunk & Sequence Lengths**:
   In batched prefill, chunk sizes vary ($C \in \{32, 64, 128, 256, 512\}$) and remaining chunk tails can be arbitrary ($C_{\text{tail}} < C$). MPSGraph graphs are optimized for fixed static shapes; dynamic shapes require shape variables (`MPSGraphTensor.shape`) or recompilation, incurring massive compilation stalls.
2. **Paged KV Incompatibility**:
   MPSGraph expects contiguous dense tensor buffers. Paged KV memory in `local-llm-runtime` is structured as discrete $16$-token blocks managed by `KVPageTable` across host and unified memory. Executing attention in MPSGraph requires either:
   - Materializing / concatenating all past KV blocks into a giant contiguous tensor (destroying zero-copy memory hierarchy and increasing memory traffic), or
   - Custom Metal shaders.
3. **Compilation Overhead**:
   First compilation and pipeline generation for even a small 3-op subgraph takes **~450 ms**! In contrast, custom Metal compute pipeline compilation takes **~15–20 ms**, and eager execution has 0 compilation lag.

---

## 3. Subgraph Microbenchmark: Eager vs Graph Compilation

We benchmarked a representative prefill subgraph:
$$\text{Input } [128, 576] \longrightarrow \text{RMSNorm} \longrightarrow \text{Linear Projection } (576 \times 576) \longrightarrow \text{SiLU Activation}$$

Benchmarked on Apple M5 Pro unified memory:

| Metric | Eager Dispatch (Operator-by-Operator) | Graph Compilation & Fusion | Notes |
| :--- | :---: | :---: | :---: |
| **Compilation + 1st Execution** | **0.00 ms** (instant) | **451.29 ms** | 450ms initial graph compilation latency |
| **Steady-State Median Latency** | **0.3286 ms** | **0.2879 ms** | 1.14x speedup on steady state |
| **Steady-State p95 Latency** | **0.3753 ms** | **0.3554 ms** | Lower latency variance |
| **Dispatches per Subgraph** | 3 dispatches | 1 dispatch | 67% reduction in host submissions |
| **Max Numerical Difference** | 0.00 (reference) | $7.81 \times 10^{-3}$ | Well within 1-ULP FP32/BF16 bound |

---

## 4. Architectural Decision & Integration Strategy

1. **Do NOT Replace Backend with Monolithic MPSGraph**:
   MPSGraph cannot handle paged KV attention blocks without huge contiguous memory copies, and its 450ms warm-up latency per static shape penalizes interactive and chunked prefill.
2. **Selective Operator Fusion (SwiGLU & MLP)**:
   Instead of wholesale graph framework replacement, operator fusion should be applied specifically to the identified prefill bottleneck: the **MLP SwiGLU block** ($\text{Gate} \times \text{Up} \times \text{SiLU} \to \text{Down}$), where fusion yields a **1.64x speedup** ($0.359\text{ms} \to 0.220\text{ms}$) while preserving zero-copy device buffers and exact numerical precision.
3. **Native Metal Prefill Paged Attention**:
   Use our custom threadgroup-tiled SIMD cooperative Metal kernel for paged attention over discrete KV blocks, maintaining 100% compatibility with M8/M12 memory residency.
