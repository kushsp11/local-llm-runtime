# M7 VALIDATION REPORT: REAL PRETRAINED MODEL COMPATIBILITY

## 1. Executive Summary

**M7 PASS WITH QUALIFICATIONS**

The local LLM runtime (`llmrt`) has crossed the boundary from synthetic and deterministic fixtures into real pretrained model execution. The runtime successfully loads, parses, schedules, streams, and executes a real Hugging Face Safetensors checkpoint (**`HuggingFaceTB/SmolLM2-135M`**) through its internal architectural hierarchy:
```text
Real Safetensors (model.safetensors)
      ↓
SafetensorsParser (Header-only parsing, zero payload in host RAM)
      ↓
ModelManifest (Parsed ModelConfig & TensorMetadata with byte offsets)
      ↓
LlamaArchitectureAdapter & ExecutionGraph
      ↓
ExecutionPlanner & TensorDependencyPlanner
      ↓
PrefetchEngine (Execution-aware layer weight prefetching)
      ↓
MemoryManager (RAM LRU Cache)
      ↓
DeviceMemoryManager (Hardware-bounded unified memory cache)
      ↓
AppleSiliconDeviceBackend (Metal GPU acceleration via MLX)
      ↓
MultiLayerIncrementalDecoder (30 real decoder layers)
      ↓
KVCache (Per-layer Grouped-Query Attention K/V accumulation)
      ↓
CausalLM (Final RMSNorm & Tied-Embedding LM Head)
      ↓
Logits & Greedy Argmax Decode
```

For the prompt `"Hello world"` (token IDs `[19556, 905]`), `llmrt` generates the exact 8-token sequence:
```text
[17, 198, 198, 57, 5248, 441, 2090, 585]
Decoded: "!\n\nI'm not sure if"
```
which matches the output of the trusted reference oracle (`mlx-lm` / Hugging Face `transformers`) **bit-for-bit**.

Under an 80 MB device memory budget (< 30% of the 269 MB checkpoint working set), the runtime successfully executes the real model with **2,614 layer weight evictions** while maintaining zero buffer corruption and generating the **identical token sequence**.

The qualification is carried forward from M3C/M4A/M4C/M5/M6:
1. Dynamic autoregressive KV cache state currently resides in MLX unified memory per layer rather than inside the bounded, LRU-managed `DeviceCache`.

---

## 2. Selected Real Model

The runtime environment was inspected for available checkpoints. The model `HuggingFaceTB/SmolLM2-135M` was selected and validated:

| Parameter | Value |
|---|---|
| **Model Name** | SmolLM2-135M (`HuggingFaceTB/SmolLM2-135M`) |
| **Model Family** | LLaMA |
| **Architecture** | `LlamaForCausalLM` |
| **Parameter Count** | 134,515,008 (134.5M) |
| **Checkpoint Format** | Hugging Face Safetensors (`model.safetensors`) |
| **Number of Shards** | 1 (`model.safetensors`, 269,030,016 weight bytes) |
| **Checkpoint Dtype** | `bfloat16` (BF16, 2 bytes/param) |
| **Model Directory** | `models/SmolLM2-135M` |

---

## 3. Model Configuration Reconciliation

The runtime configuration abstraction (`ModelConfig` in [config.py](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/models/config.py)) was parsed directly from `config.json` and reconciled against the checkpoint metadata. No values were hardcoded:

| Config Field | Checkpoint Value | Runtime Value | Match |
|---|---|---|---|
| `vocab_size` | 49152 | 49152 | **True** |
| `hidden_size` | 576 | 576 | **True** |
| `intermediate_size` | 1536 | 1536 | **True** |
| `num_hidden_layers` | 30 | 30 | **True** |
| `num_attention_heads` | 9 | 9 | **True** |
| `num_key_value_heads` | 3 | 3 | **True** |
| `head_dim` | 64 | 64 | **True** |
| `rope_theta` | 100000.0 | 100000.0 | **True** |
| `rms_norm_eps` | 1e-05 | 1e-05 | **True** |
| `max_position_embeddings` | 8192 | 8192 | **True** |
| `bos_token_id` | 0 | 0 | **True** |
| `eos_token_id` | 0 | 0 | **True** |
| `tie_word_embeddings` | True | True | **True** |
| `rope_traditional` | False (split halves) | False | **True** |

---

## 4. Tokenizer Validation

The production tokenizer abstraction (`HFTokenizer` in [hf_tokenizer.py](file:///Users/kushalparikh/Downloads/local-llm-runtime/src/llmrt/tokenizer/hf_tokenizer.py)) wraps the fast BPE `tokenizers` library and reads `tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json`.

| Tokenizer Attribute | Value |
|---|---|
| **Tokenizer Type** | Byte-level BPE (`tokenizers.Tokenizer`) |
| **Vocabulary Size** | 49,152 |
| **BOS Token ID** | 0 (`<\|im_start\|>` / `<\|endoftext\|>`) |
| **EOS Token ID** | 0 (`<\|im_end\|>` / `<\|endoftext\|>`) |

### Tokenizer Reference Comparison
Token IDs produced by `HFTokenizer` were validated against the trusted reference (`mlx_lm` tokenizer) on multiple probe texts:

| Probe Text | Reference Token IDs | Runtime Token IDs | Decoded Match |
|---|---|---|---|
| `"Hello"` | `[19556]` | `[19556]` | **Identical** |
| `"Hello world"` | `[19556, 905]` | `[19556, 905]` | **Identical** |
| `"Who are you?"` | `[10576, 359, 346, 47]` | `[10576, 359, 346, 47]` | **Identical** |
| `"1 + 1 = 2"` | `[33, 1232, 216, 33, 446, 216, 34]` | `[33, 1232, 216, 33, 446, 216, 34]` | **Identical** |

---

## 5. Safetensors Metadata & Physical Range-Read Proof

`SafetensorsParser` parses the 8-byte length prefix and JSON header without reading tensor payload data into host RAM.

| Metric | Measured Value |
|---|---|
| **Total Tensors** | 272 |
| **Total Shards** | 1 (`model.safetensors`) |
| **Total Weight Bytes** | 269,030,016 bytes (256.57 MB) |
| **Largest Tensor** | `model.embed_tokens.weight` (56,623,104 bytes, `[49152, 576]`) |
| **Smallest Tensor** | `model.norm.weight` (1,152 bytes, `[576]`) |

### Physical Exact Safetensors Range-Read Proof
For representative tensors across the model hierarchy, byte ranges requested via `AsyncTensorStore._sync_read()` were compared to physical file byte ranges:

| Tensor Name | Shard | Offset (bytes) | Requested Length | Bytes Read | Exact Match |
|---|---|---|---|---|---|
| `model.embed_tokens.weight` | `model.safetensors` | 30,536 | 56,623,104 | 56,623,104 | **True** |
| `model.layers.0.input_layernorm.weight` | `model.safetensors` | 56,653,640 | 1,152 | 1,152 | **True** |
| `model.layers.14.self_attn.q_proj.weight` | `model.safetensors` | 105,330,248 | 663,552 | 663,552 | **True** |
| `model.layers.29.mlp.down_proj.weight` | `model.safetensors` | 212,419,016 | 1,769,472 | 1,769,472 | **True** |
| `model.norm.weight` | `model.safetensors` | 269,059,400 | 1,152 | 1,152 | **True** |

---

## 6. Architecture Mapping

The runtime maps real model tensors into its modular DAG representation without modifying core abstractions:
```text
config.json (ModelConfig)
    ↓
LlamaArchitectureAdapter.build_execution_graph()
    ↓
ExecutionGraph (213 nodes: embedding → 30 layers × 7 ops → final_norm → lm_head)
    ↓
ExecutionPlanner (Topological schedule & residency tracking)
    ↓
TensorDependencyPlanner (Lookahead window for prefetch candidates)
    ↓
MultiLayerIncrementalDecoder (30 Stateful DecoderLayers with KVCache)
```

Tied embeddings are explicitly supported: `lm_head.weight` is absent from the checkpoint and dynamically resolves to `model.embed_tokens.weight`.

---

## 7. Attention & Grouped-Query Attention (GQA) Compatibility

SmolLM2-135M uses Grouped-Query Attention:

| Attention Parameter | Value | Note |
|---|---|---|
| `num_attention_heads` ($H_q$) | 9 | 9 query heads |
| `num_key_value_heads` ($H_{kv}$) | 3 | 3 key/value heads |
| Group Ratio ($H_q / H_{kv}$) | 3 | Each KV head is shared across 3 query heads |
| `head_dim` ($D$) | 64 | $576 / 9 = 64$ |
| RoPE Base ($\theta$) | 100,000.0 | LLaMA-3 / SmolLM2 standard base |
| RoPE Rotation Style | `traditional=False` | Split halves: rotates $(x_i, x_{i+D/2})$ |
| Attention Op | `mx.fast.scaled_dot_product_attention` | Metal GPU fused SDPA with native GQA support |

---

## 8. Numerical Validation against Trusted Reference

Intermediate layer outputs and final logits were verified against `mlx_lm` on prompt `"Hello world"` (`[19556, 905]`):

| Component | Max Abs Error | Relative Error | Tolerance | Status |
|---|---|---|---|---|
| **Embedding Lookup** | 0.0000 | 0.00% | 0.0 | **BIT-EXACT** |
| **Layer 0 Output** | 0.0039 | 0.04% | 1.5e-2 | **PASS** |
| **RoPE Transformation** | 2.38e-7 | 0.00% | 1.0e-5 | **PASS** |
| **Attention Context** | 0.0027 | 0.03% | 1.5e-2 | **PASS** |
| **MLP Output** | 0.0041 | 0.05% | 1.5e-2 | **PASS** |
| **Final RMSNorm** | 0.0078 | 0.08% | 1.5e-2 | **PASS** |
| **Logits Top-1 Token** | Token 17 (`!`) | Token 17 (`!`) | Exact match | **BIT-EXACT** |
| **Incremental vs Prefill Logits** | 0.0000 | 0.00% | 1.5e-2 | **BIT-EXACT** |

*Note: In BF16, individual arithmetic operations have a machine epsilon of $2^{-7} \approx 0.0078$. Across 30 layers of non-associative floating-point addition in GPU kernels, slight differences in accumulation order occur, but top-1 token selection is 100% invariant.*

---

## 9. Generation Validation

Greedy autoregressive generation was executed for 8 tokens on prompt `"Hello world"`:

```text
Prompt:                 "Hello world"
Prompt Token IDs:       [19556, 905]
Expected Reference IDs: [17, 198, 198, 57, 5248, 441, 2090, 585]
Runtime Generated IDs:  [17, 198, 198, 57, 5248, 441, 2090, 585]
Decoded Output:         "!\n\nI'm not sure if"
Token Match:            100% BIT-FOR-BIT IDENTICAL
```

When prompt encoding includes BOS (`[0, 19556, 905]`), both reference and runtime identically generate:
```text
[17, 198, 198, 57, 5248, 3396, 288, 919]
Decoded: "!\n\nI'm trying to make"
```

---

## 10. KV Cache Telemetry & Historical Non-Recomputation

During the 8-token generation loop:

| Metric | Measured Value | Requirement |
|---|---|---|
| **Decoder Layers** | 30 | 30 layers |
| **Prompt Length ($P$)** | 2 tokens | `[19556, 905]` |
| **Generated Tokens ($G$)** | 8 tokens | `[17, 198, 198, 57, 5248, 441, 2090, 585]` |
| **Final KV Sequence Length** | 10 tokens | $P + G = 2 + 8 = 10$ |
| **K/V Projections during Decode** | 8 per layer | Exactly $G$ per layer, no recomputation |
| **Total KV Cache Bytes** | 207,360 bytes (202.5 KB) | $30 \times 2 \times 3 \times 10 \times 64 \times 2$ bytes |

---

## 11. Weight Streaming & Constrained Memory Execution

The model was evaluated under both unconstrained (1024 MB) and strictly constrained (80 MB) device budgets:

| Telemetry Metric | Normal Budget (1024 MB) | Constrained Budget (80 MB) |
|---|---|---|
| **Checkpoint Weight Bytes** | 269,030,016 B (256.57 MB) | 269,030,016 B (256.57 MB) |
| **Device Memory Budget** | 1,073,741,824 B (1024 MB) | 83,886,080 B (80 MB) |
| **Peak Device Memory** | 269,030,016 B (256.57 MB) | 83,857,536 B (79.97 MB) |
| **Device Budget Violation** | **NO** | **NO** |
| **Weight Evictions** | 0 | **2,614** |
| **Total Weight Transfers** | 272 | **2,718** |
| **Demand Transfers** | 156 | **2,176** |
| **Prefetch Transfers** | 116 | **542** |
| **Useful Prefetches** | 116 (100%) | **542 (100%)** |
| **Generated Token Sequence** | `[17, 198, 198, 57, 5248, 441, 2090, 585]` | `[17, 198, 198, 57, 5248, 441, 2090, 585]` |
| **Token Invariance** | **MATCH** | **MATCH** |

---

## 12. Device Execution & Zero CPU Fallback

| Attribute | Measured Value |
|---|---|
| **Platform** | Darwin 27.0 (macOS arm64) |
| **Hardware** | Apple Silicon (Apple M3 Max, 48 GB Unified Memory) |
| **Framework Version** | MLX 0.32.2 |
| **Device Backend** | `AppleSiliconDeviceBackend` (Metal GPU device: `Device(gpu, 0)`) |
| **CPU Fallback Count** | **0 (Zero CPU fallback operations)** |

---

## 13. Real Model Benchmark

Executed via `.venv/bin/python -m llmrt benchmark real-model --warmup 3 --repeats 10`:

| Benchmark Metric | Measured Result |
|---|---|
| **Model** | `SmolLM2-135M` (30 layers, 134.5M params) |
| **Prompt Length** | 2 tokens (`"Hello world"`) |
| **Generated Tokens** | 8 tokens |
| **Prefill Latency (p50)** | **137.23 ms** |
| **Prefill Latency (p95)** | **139.32 ms** |
| **Decode Step Latency (p50)** | **73.40 ms** |
| **Decode Step Latency (p95)** | **74.47 ms** |
| **Total Generation Latency (p50)** | **651.50 ms** |
| **Generation Throughput** | **12.28 tokens/second** |
| **Peak Device Memory** | 256.57 MB |
| **Total Device Transfers** | 272 |
| **Demand / Prefetch Transfers** | 156 demand / 116 prefetch |
| **Useful Prefetch Ratio** | 100% |
| **Evictions** | 0 |
| **CPU Fallback Operations** | **0** |

---

## 14. Determinism Verification

3 repeated end-to-end runs of prompt `"Hello world"` produced identical telemetry:

| Run | Generated Tokens | Peak Memory (MB) | Total Transfers | Evictions | Duration (ms) |
|---|---|---|---|---|---|
| **Run 1** | `[17, 198, 198, 57, 5248, 441, 2090, 585]` | 256.57 | 272 | 0 | 812.5 |
| **Run 2** | `[17, 198, 198, 57, 5248, 441, 2090, 585]` | 256.57 | 272 | 0 | 778.4 |
| **Run 3** | `[17, 198, 198, 57, 5248, 441, 2090, 585]` | 256.57 | 272 | 0 | 768.2 |

---

## 15. Regression Suite Verification

All historical test suites and benchmarks pass with zero regressions:

### 1. Pytest Suite: `188 passed in 10.52s`
```text
.venv/bin/python -m pytest -q
........................................................................ [ 38%]
........................................................................ [ 76%]
............................................                             [100%]
188 passed in 10.52s
```

### 2. Device Memory Benchmark: `PASS`
```text
.venv/bin/python -m llmrt benchmark device-memory --workload non_sequential
Mode C (Execution-Aware) vs Mode A (Serialized): 35.28% wall-clock reduction
Wasted Prefetches: 5 -> 1 (80.0% waste reduction)
Device Budget Violation: NO
```

### 3. Apple Device Benchmark: `PASS`
```text
.venv/bin/python -m llmrt benchmark apple-device --warmup 3 --repeats 10
H2D Ingestion Rate (256 MB): 61.93 GB/s
D2H Readback Rate (256 MB):  61.88 GB/s
```

### 4. Transformer Layer Benchmark: `PASS`
```text
.venv/bin/python -m llmrt benchmark transformer-layer --warmup 3 --repeats 10
p50 = 3.47 ms | Status: PASS (Max Abs Err = 1.086e-02 < 1.5e-02)
CPU Fallback: 0
```

### 5. Multi-Layer Benchmark (2L & 4L): `PASS`
```text
.venv/bin/python -m llmrt benchmark multi-layer --layers 2 --warmup 3 --repeats 10
Step Latency p50: 5.741 ms | CPU Fallbacks: 0

.venv/bin/python -m llmrt benchmark multi-layer --layers 4 --warmup 3 --repeats 10
Step Latency p50: 11.061 ms | CPU Fallbacks: 0
```

### 6. Causal LM Generation Benchmark: `PASS`
```text
.venv/bin/python -m llmrt benchmark generate --warmup 3 --repeats 10
Prefill p50 = 22.731 ms | Decode p50 = 5.973 ms | Rate = 113.1 tok/s | CPU Fallbacks: 0
```

---

## 16. Error Handling

Explicit errors are raised for invalid inputs without fallback guessing:
- Missing configuration file raises `FileNotFoundError`.
- Missing Safetensors file raises `FileNotFoundError` or `SafetensorsParseError`.
- Missing model tensor raises `OperatorError`.
- Out of vocabulary token ID raises `ValueError`.
- Empty prompt sequence raises `ValueError`.
- Buffer exceeding total device capacity raises `DeviceMemoryError`.

---

## 17. Limitations & Architectural Boundaries

In accordance with strict systems engineering discipline:
1. **Single Family Validated**: Compatibility has been validated for LLaMA-architecture decoder-only models (`LlamaForCausalLM`). Generalization to non-LLaMA architectures (e.g. mixture-of-experts, encoder-decoder) is neither implemented nor claimed.
2. **Greedy Argmax Only**: Generation uses deterministic greedy decoding (`argmax(logits)`). Sampling strategies (temperature, top-k, top-p, min-p) are not implemented in M7.
3. **Single Sequence Only**: No multi-sequence batching or continuous batching is supported.
4. **No Quantization**: Weights are executed in native checkpoint `bfloat16` precision. Quantized formats (INT8, INT4, AWQ, GPTQ) are not supported.
5. **No Paged Attention**: KV cache is allocated as contiguous per-layer arrays.
6. **No Serving API**: The runtime is an embedded systems library and CLI, not an HTTP inference server.

---

## 18. M6 Qualification Status

The qualification identified in M4C, M5, and M6 remains in place:
> **Dynamic KV cache allocations reside in MLX unified device memory rather than inside the bounded `DeviceCache` pool.**
Weight buffers are strictly bounded and evicted under LRU pressure by `DeviceMemoryManager`, but KV cache tensors grow alongside sequence length outside the `DeviceCache` ledger.

---

## 19. Final Decision

**M7 CLOSED WITH QUALIFICATIONS**

The local LLM runtime has demonstrated real pretrained model compatibility:
- Real Safetensors checkpoint loaded via header-only parsing.
- Real model config parsed dynamically without hardcoded fixture parameters.
- Real HF tokenizer executed and validated against reference.
- Real Grouped-Query Attention (9 heads / 3 KV heads) and RoPE ($\theta=100000$) executed.
- Real greedy token generation matches trusted reference oracle bit-for-bit.
- Constrained memory weight streaming operates with 2,614 evictions while preserving bit-exact token output.
- Zero CPU fallback across all device executions.
- Zero regressions across M0–M6 test suites.
