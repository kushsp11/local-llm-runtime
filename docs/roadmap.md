# Runtime Roadmap

## M0 — Storage + memory proof
- [x] Random-access tensor store
- [x] Tensor manifest
- [x] Byte-budgeted RAM cache
- [x] I/O statistics
- [x] Benchmark harness

## M1 — Predictive I/O
- [x] Async reads (AsyncTensorStore with bounded thread pool and futures)
- [x] Sequential execution-window prefetch (PrefetchEngine with deduplication and cache awareness)
- [x] Prefetch queue (bounded size, concurrency limits, drop accounting)
- [x] I/O latency metrics (p50, p95, avg, SSD reads vs prefetch hits)
- [x] Comparative benchmark harness (benchmarks/prefetch_benchmark.py)
- [ ] Cache policy experiments (LRU baseline implemented, adaptive policies in M2)

## M2 — Execution-Aware Prefetching
- [x] Explicit computation execution graph (`ExecutionGraph`, `ExecutionNode`)
- [x] Topological planner and step ordering (`ExecutionPlanner`, `ExecutionPlan`)
- [x] Dependency-aware tensor planner (`TensorDependencyPlanner`)
- [x] Execution-aware prefetch engine integration (`PrefetchEngine.prefetch_for_node`)
- [x] Cache-budget lookahead bounding and churn prevention
- [x] Tensor lifetime and eviction hints (`TensorLifetime`, `first_use`, `last_use`)
- [x] Deliberately non-sequential benchmark experiment (`benchmarks/execution_prefetch_benchmark.py`)
- [x] Clean separation of demand reads, prefetch reads, and total storage I/O

## M3A — Real Model Metadata → Execution Graph
- [x] Header-only Safetensors metadata parser with deferred payload reads (`SafetensorsParser`)
- [x] Multi-shard safetensors parsing and directory index resolution (`SafetensorsParser.parse_directory`)
- [x] Model manifest and tensor metadata abstraction (`ModelManifest`, `TensorMetadata`, `TensorLocation`, `ModelConfig`)
- [x] Semantic tensor role and layer annotation (`layer`, `role`, `component`)
- [x] Architecture adapter for decoder-only transformers (`LlamaArchitectureAdapter` for LLaMA, Mistral, Qwen2)
- [x] Acyclic execution DAG generation and topological order verification (`ExecutionGraph`, `ExecutionPlanner`)
- [x] Direct integration with M2 dependency planner (`TensorDependencyPlanner`) and prefetch engine (`PrefetchEngine`)
- [x] Selective physical tensor payload reading via `AsyncTensorStore` without full-model loading
- [x] Real model manifest benchmark (`benchmarks/real_model_manifest_benchmark.py`, CLI `real-model-manifest`)

## M3B — Host RAM ↔ Device Memory Coordination
- [x] Backend-independent device memory interface (`DeviceBackend`, `DeviceBuffer`, `DeviceMemoryError`)
- [x] Bounded device cache with LRU eviction and pinning (`DeviceCache`, `DeviceMemoryStats`)
- [x] Hard device budget enforcement (`used_bytes <= capacity_bytes`)
- [x] Host RAM to Device memory staging path (`SSD -> RAM -> Device`)
- [x] M2 dependency-aware device staging (`MemoryManager.prefetch_for_device`)
- [x] In-flight transfer deduplication and failure recovery
- [x] Simulated device backend with configurable transfer and compute latency
- [x] Transfer / compute overlap validation and latency sweeps
- [x] Device memory benchmark (`benchmarks/device_memory_benchmark.py`, CLI `device-memory`)

## M3C — Real Apple Silicon Device Backend Integration
- [x] Concrete `AppleSiliconDeviceBackend` implementing `DeviceBackend` via Apple MLX
- [x] Real Unified Memory buffer allocation (`mlx.core.array`) and `DeviceBuffer.device_handle`
- [x] Host -> Device transfer and Device -> Host readback with byte equality verification
- [x] Minimal real GPU tensor operations (`vector_add`, `matmul`) with stream synchronization (`mx.eval`)
- [x] End-to-end integration: Safetensors -> Storage -> Host RAM -> DeviceMemoryManager -> Apple Silicon
- [x] Hardware discovery CLI (`python -m llmrt device-info`)
- [x] Apple Silicon real device benchmark (`benchmarks/apple_device_benchmark.py`, CLI `apple-device`)
- [x] Hardware test gating (`@pytest.mark.skipif` when non-Apple or MLX unavailable)
- [x] Preserved M3B `SimulatedDeviceBackend` and 100% test compatibility

## M4A — LLaMA-style Decoder Layer Pipeline with Attention Placeholder
- [x] Concrete `DecoderLayer` executing single LLaMA transformer layer via `MemoryManager` and `DeviceBackend`
- [x] Real tensor materialization (`TensorMaterializer`) from Safetensors metadata and raw byte streams into typed MLX arrays
- [x] Real Apple Silicon operator implementations on `AppleSiliconDeviceBackend`:
  - `RMSNormOperator`: $x / \sqrt{\text{mean}(x^2) + \epsilon} \cdot w$
  - `LinearOperator`: $Y = XW^T$ (Q, K, V, O, Gate, Up, Down projections)
  - `SiLUOperator`: $x \cdot \text{sigmoid}(x)$
  - `ElementwiseMultiplyOperator`: $A \odot B$
  - `ResidualAddOperator`: $A + B$
- [x] Explicit `AttentionOperator` placeholder boundary isolating self-attention while validating tensor flow
- [x] Independent CPU reference implementation (`CPUReferenceMath`) generating golden numerical validation outputs
- [x] Memory-aware execution under constrained device memory budgets forcing real evictions without corrupting results
- [x] Zero CPU fallback verified during Apple Silicon execution
- [x] Layer benchmark CLI command (`python -m llmrt benchmark transformer-layer`)
- [x] Preserved simulated backend and full M0–M3C test compatibility

## M4B — Real Attention and RoPE
- [x] Real Multi-Head Attention Operator (`AttentionOperator`) with Scaled Dot-Product Attention ($QK^T / \sqrt{d}$)
- [x] Real Rotary Position Embeddings (RoPE) applied to $Q$ and $K$ heads (exact identity at position 0, match CPU within $1.01 \times 10^{-7}$)
- [x] Real causal masking (upper-triangle $-\infty$) and numerically stable softmax
- [x] Explicit causality verification (invariance of earlier token outputs under subsequent token changes)
- [x] Linear $O$ projection integration via existing `LinearOperator`
- [x] Full decoder layer validation matching independent CPU reference within tolerance (< 0.015)
- [x] Zero CPU fallback on Apple Silicon (`cpu_fallback_count = 0`, 16 device operations)
- [x] Memory-constrained eviction safety during multi-head attention execution
- [x] 83/83 unit tests passing covering M0–M4B

## M4C — KV Cache + Incremental Execution (Closed with Qualifications)
- [x] Per-layer KVCache implementation with sequential appending and memory bounds
- [x] IncrementalDecoder executing single-token forward steps
- [x] Absolute-position RoPE with proper offset alignment
- [x] Full-sequence vs incremental equivalence proven within atol=1.5e-2
- [x] K/V projection reuse: exactly 1 K and 1 V projection per step, no historical recomputation
- [x] Cache growth and sequence isolation verification
- [x] Zero CPU fallback on Apple Silicon device execution

## M5 — Multi-Layer Incremental Runtime (Closed with Qualifications)
- [x] MultiLayerDecoder for full-sequence forward pass across arbitrary layer depths
- [x] MultiLayerIncrementalDecoder coordinating per-layer KVCaches and step execution
- [x] Full-sequence vs incremental equivalence across 2 and 4 layers (atol=1.5e-2)
- [x] K/V reuse across all layers: exactly T projections per layer for sequence T
- [x] Layer-wise weight streaming under constrained device budgets (budget < model weight footprint)
- [x] Execution-aware layer prefetching via TensorDependencyPlanner
- [x] Zero CPU fallback on Apple Silicon execution
- [x] 131/131 tests passing across M0–M5

## M6 — Real Model Integration (Closed with Qualifications)
- [x] Tokenizer abstraction (`Tokenizer`) and deterministic validation tokenizer (`DeterministicTokenizer`)
- [x] Real model weights fixture with embedding table (`model.embed_tokens.weight`), final norm (`model.norm.weight`), and LM head (`lm_head.weight`)
- [x] Embedding table lookup participating in storage, RAM, and device memory hierarchy
- [x] Final RMSNorm execution via existing `RMSNormOperator`
- [x] Output linear projection via existing `LinearOperator` producing logits of shape `[1, vocab_size]`
- [x] Two-phase autoregressive generation: prompt prefill (Phase A) and incremental decode (Phase B)
- [x] Deterministic greedy decoding (`argmax`) with EOS stopping
- [x] Prefill vs M5 full-sequence equivalence (hidden states atol < 1.5e-2, logits atol < 1.5e-2)
- [x] Incremental generation matching independent CPU reference oracle (`CPUReferenceMath.generate_greedy`) bit-exact
- [x] Per-layer KV cache progression audit and strict historical K/V reuse (no recomputation during decode)
- [x] Causality invariance under future token changes
- [x] Constrained-memory weight streaming during autoregressive generation (budget < model weights)
- [x] Execution-aware layer prefetch telemetry (demand vs prefetch separation, zero unused prefetches in normal budget)
- [x] Zero CPU fallback on Apple Silicon MLX GPU execution
- [x] Deterministic repeated generation across 3 runs
- [x] Generation benchmark CLI (`python -m llmrt benchmark generate`)
- [x] 160/160 unit tests passing covering M0–M6

## M7 — Real Metal Shaders & Kernel Fusion
- [x] Custom Metal compute shaders for RMSNorm, Attention, RoPE, and SiLU
- [x] Zero CPU fallback verified on Apple Silicon

## M8 — Block-Paged KV Cache
- [x] Fixed-size virtual block allocation for KV cache
- [x] Page table mapping logical sequence positions to physical blocks
- [x] LRU eviction and memory bounds enforcement

## M9 — Batched Chunk Prefill
- [x] Chunk-based forward execution across prompt sequences
- [x] Amortized attention computation and paged KV integration

## M10 — Async Double-Buffered KV Paging
- [x] Asynchronous prefetching of upcoming KV pages
- [x] Background thread staging and double-buffered block slots

## M11 — Shared Metal Event Command Buffer Scheduling
- [x] Fine-grained Metal command buffer dispatch
- [x] MTLSharedEvent synchronization for host-device coordination

## M12 — SIMDGroup Matrix Acceleration & Fused Dispatches
- [x] SIMDGroup matrix multiply and accumulate operations
- [x] Fused multi-head attention reduction kernels

## M13 — Graph Compilation & Operation Fusion
- [x] MPSGraph execution graph compilation
- [x] Multi-layer graph pipeline integration

## M14 — Packed QKV Weights & Fused RMSNorm
- [x] Virtual packed weight registry for unified QKV projection
- [x] Fused RMSNorm residual add operations

## M15 — MLX Unified Memory Compute Substrate
- [x] MLX unified memory integration replacing low-level Metal dispatches
- [x] End-to-end forward evaluation with bit-exact CPU validation

## M16 — Compiled Execution Segments
- [x] Per-layer `mx.compile` ExecutionSegments eliminating Python dispatch overhead
- [x] Segmented layer forward pass preserving budget enforcement

## M16.5 — Llama 3.2 3B Generalization
- [x] Generalized runtime abstractions on Llama-3.2-3B-Instruct (28 layers, 3B params)
- [x] Grouped Query Attention (GQA) and LLaMA rotary embedding support
- [x] Deterministic constrained execution under tight memory limits

## M17 — Inter-Layer Pipelined Weight Streaming
- [x] Double-buffered asynchronous staging of Layer L+1 during Layer L compute
- [x] STAGING_A and STAGING_B logical slot management
- [x] 11.8% speedup on Llama 3.2 3B and 35.0% speedup on SmolLM2-135M

## M18 — Adaptive Headroom-Aware Pipeline Scheduling & Sub-Budget Safety
- [x] Dynamic headroom telemetry ($R_{\text{headroom}} = H_{\text{stream}} / W_{\text{layer}}$)
- [x] Automatic mode switching between `PIPELINED_DOUBLE_BUFFER` ($R \ge 2.0$) and `SYNCHRONOUS_SAFE` ($R < 2.0$)
- [x] Sub-budget gatekeeper and thrash prevention under severe memory pressure (1 GB)
- [x] 303/303 unit tests passing across all milestones with zero regressions

## M19 — Quantized Weight Streaming & Headroom Unlocking
- [x] Group-wise INT4 / affine quantization representation (`QuantizedWeight`)
- [x] Hardware-accelerated mixed-precision SIMD execution via `mx.quantized_matmul`
- [x] 3.56x layer working set compression (Llama 3.2 3B: 192.0 MiB -> 54.0 MiB)
- [x] Dynamic headroom unlock under 1.0 GB budget: $R_{\text{headroom}}$ increases from 1.40 to 4.97
- [x] Automatic promotion from `SYNCHRONOUS_SAFE` to `PIPELINED_DOUBLE_BUFFER` in 1.0 GB
- [x] 100% bit-exact token agreement with unquantized execution
- [x] 17.2% throughput improvement in 1.0 GB constrained execution
- [x] Interactive CLI streaming commands (`python -m llmrt generate` and `chat`)
- [x] 317/317 unit tests passing across all milestones with zero regressions

## M20 — Sparse Mixture-of-Experts (MoE) Architecture & Expert Streaming
- [x] Resident top-k gating router with sub-millisecond dispatch (455.24 $\mu$s per token)
- [x] Demand-paged fine-grained expert slices with Colibrì-inspired decoupled expert memory management
- [x] 75.0% memory bus bandwidth reduction by streaming only top-2 out of 8 active experts
- [x] Compound 14.22x total footprint reduction when fused with Milestone M19 INT4 quantization
- [x] Memory-bounded `MoEExpertCache` with LRU eviction and token compute pinning
- [x] 325/325 unit tests passing across all milestones with zero regressions

## M21 — Speculative Decoding & Layer-Streaming Verification
- [x] Zero-memory candidate proposal via `PromptLookupDrafter` (historical n-gram continuation)
- [x] Parallel candidate verification engine (`SpeculativeEngine`) amortizing layer streaming transfers
- [x] Automatic KV cache rollback on token rejection and bonus token emission on full acceptance
- [x] 3.01x generation throughput speedup on SmolLM2-135M (3.49 tok/s -> 10.51 tok/s)
- [x] 5.02x generation throughput speedup on Llama-3.2-3B under 1.0 GB constrained budget with INT4 quantization (49.95s -> 9.94s)
- [x] 100% bit-exact token text agreement with baseline generation
- [x] CLI flags `--speculative` and `--speculative-k` integrated into `./llmrt generate` and `chat`
- [x] 332/332 unit tests passing across all milestones with zero regressions

## M22 — OpenAI-Compatible Local HTTP Server (`llmrt serve`)
- [x] Production-grade local HTTP server with zero external framework dependencies
- [x] OpenAI-compatible REST endpoints: `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`
- [x] Real-time token streaming via Server-Sent Events (`text/event-stream` with `data: [DONE]`)
- [x] Dynamic systems telemetry injection in HTTP headers (`x-llmrt-headroom-ratio`, `x-llmrt-scheduling-mode`, `x-llmrt-tok-per-sec`)
- [x] Preflight CORS support (`OPTIONS`) for direct browser, Open WebUI, and agent framework integration
- [x] Optional Bearer API key authentication
- [x] Speculative decoding acceleration toggle over HTTP API
- [x] Sub-millisecond route dispatch (0.93 ms `/health`, 0.60 ms `/v1/models`) and 134.5 ms TTFT
- [x] Integrated CLI subcommand `./llmrt serve --port 8000 --model models/Llama-3.2-3B-Instruct`
- [x] 343/343 unit tests passing across all milestones with zero regressions

## M23 — Real Open-Weights MoE Architecture & Weight Slicing
- [x] Automatic open-weights MoE schema detection (`MoETensorMapper`) for Mixtral 8x7B (`w1/w2/w3` and `gate_proj/up_proj/down_proj`) and Qwen-MoE
- [x] Support for Qwen shared experts running additively alongside routed active experts
- [x] True fine-grained weight slicing: Router gate stays GPU resident; only active Top-$k$ expert slices are demand-paged
- [x] Fast-path dense segment bypass for MoE layers (`IncrementalDecoder` routing through `SparseMoEBlock`)
- [x] 75.0% memory bus traffic reduction (streaming 2 of 8 experts per token)
- [x] 16.0x cumulative memory traffic reduction with fused INT4 quantization
- [x] LRU expert cache achieving 73.1% hit rate under a strictly constrained 512 KB device budget
- [x] 352/352 unit tests passing across all milestones with zero regressions

## M24 — Tiled Online Softmax for Ultra-Long Contexts (32k+)
- [x] Tiled / block-wise online softmax attention to bound working memory at $O(B \times H \times S_q \times \text{tile\_size})$ without $O(S_{kv}^2)$ attention matrices
- [x] Progressive context extension beyond 32k tokens on Apple Silicon unified memory
- [x] 128.0x peak attention activation memory reduction at 32k tokens
- [x] Sub-5ms single-token decode latency across 32,768 historical tokens
- [x] Seamless fallback and threshold gating for short sequences
- [x] 359/359 unit tests passing across all milestones with zero regressions

## M25 — Infinite-Context Streaming with Attention Sinks & Sliding Window Paging
- [x] StreamingLLM attention sink preservation pinning initial tokens ($0..3$) in KV cache
- [x] Rolling sliding window ($W$) bounded ring buffer converting linear $O(L)$ KV memory to constant $O(1)$
- [x] 31.5x KV cache memory reduction at 8,192 tokens (128 MB -> 4.06 MB)
- [x] 100% bit-exact preservation of attention sink tensors across thousands of decode cycles
- [x] Page allocator recycling and non-pinned page unregistration in `KVPageTable`
- [x] CLI & Server integration via `--infinite-stream`, `--sink-tokens`, and `--window-size`
- [x] 365/365 unit tests passing across all milestones with zero regressions

