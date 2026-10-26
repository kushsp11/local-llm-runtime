# M13 Prefill Execution Path Profile & Bottleneck Analysis

## 1. Executive Summary

This profile analyzes the batched prefill execution path in `local-llm-runtime` for `HuggingFaceTB/SmolLM2-135M` (30 layers, hidden=576, intermediate=1536, 9 Q heads, 3 KV heads, $d_{\text{head}}=64$, GQA, BF16).

Crucially, in **decode**, single-token attention across large past contexts was the dominant scaling bottleneck (growing quadratically without fused dispatch, addressed in M12).
In **prefill**, however, the computation is dominated by **dense feed-forward matrix multiplications (MLP: gate, up, down projections)** and **QKV projections**, while causal attention accounts for only **6.5% – 7.9%** of the layer latency.

---

## 2. Prefill Operator Breakdown per Layer

For a single transformer layer executing a prefill chunk across chunk sizes $C \in \{32, 64, 128, 256, 512\}$, the measured wall-clock latencies (in milliseconds) and percentage shares on Apple M5 Pro are:

| Component | Ops Launched | $C=32$ (ms) | $C=64$ (ms) | $C=128$ (ms) | $C=256$ (ms) | $C=512$ (ms) | Share (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Input RMSNorm** | 1 | 0.225 | 0.200 | 0.172 | 0.158 | 0.157 | ~6.7% |
| **Q, K, V Projections** | 3 | 0.624 | 0.651 | 0.499 | 0.432 | 0.447 | **18.4% – 20.6%** |
| **RoPE (Q & K)** | 2 | 0.342 | 0.343 | 0.274 | 0.262 | 0.269 | ~10.9% |
| **Causal Paged Attention** | 1 | 0.209 | 0.247 | 0.168 | 0.169 | 0.197 | **6.5% – 7.9%** |
| **O Projection (Linear)** | 1 | 0.235 | 0.233 | 0.161 | 0.145 | 0.162 | ~6.4% |
| **Residual 1 (Vector Add)** | 1 | 0.166 | 0.162 | 0.143 | 0.129 | 0.131 | ~5.5% |
| **Post-Attn RMSNorm** | 1 | 0.214 | 0.210 | 0.169 | 0.154 | 0.162 | ~6.5% |
| **MLP (Gate, Up, SiLU, Mul, Down)** | 5 | 1.041 | 0.958 | 0.787 | 0.774 | 0.855 | **30.4% – 34.0%** |
| **Residual 2 (Vector Add)** | 1 | 0.187 | 0.153 | 0.137 | 0.131 | 0.132 | ~5.6% |
| **Total per Layer** | **16** | **3.245** | **3.157** | **2.511** | **2.354** | **2.513** | **100.0%** |

### Per-Chunk Dispatch and Operation Count
Across the entire 30-layer model, each prefill chunk triggers:
* **Embedding lookup**: 1 op
* **Per layer**: 16 ops (RMSNorm $\times 2$, Linear $\times 6$, RoPE $\times 2$, Attention $\times 1$, Vector Add $\times 2$, SiLU $\times 1$, Mul $\times 1$)
* **Model total per chunk**: $1 + 30 \times 16 + 2 \text{ (final norm + lm\_head)} = \mathbf{483\text{ individual device operations}}$!

---

## 3. Bottleneck Identification

1. **MLP Block Dominates (~32% of total runtime)**:
   The MLP block computes $[C, 576] \to [C, 1536]$ for both gate and up projections, applies SiLU activation, performs element-wise multiplication, and projects back $[C, 1536] \to [C, 576]$ via down projection.
   This requires 3 distinct matrix multiplications, 2 elementwise passes, and 5 separate command dispatches per layer.
2. **QKV Projections (~19% of total runtime)**:
   Three separate linear projections are dispatched serially from the normalized input.
3. **Dispatch Overhead and Fragmented Kernel Launches**:
   With 16 distinct operations per layer, a 512-token prompt split into 128-token chunks triggers $4 \times 483 = \mathbf{1,932\text{ operator dispatches}}$.
4. **Attention is NOT the Primary Bottleneck in Prefill**:
   Unlike decode (where attention scales linearly with history and lacks parallelism across tokens), prefill chunks run fast batched tensor contractions where attention is only ~7% of execution time. Therefore, optimizing prefill must focus on **operator fusion (e.g. SwiGLU / MLP fusion, RMSNorm+GEMM)** alongside chunked attention kernel design.
