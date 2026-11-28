"""M6 — Causal Language Model Generation Pipeline.

Orchestrates:
1. Tokenizer (encode text -> token IDs, decode token IDs -> text)
2. Token Embedding (lookup in model.embed_tokens.weight via MemoryManager)
3. Multi-Layer Incremental Decoder (M5 execution-aware prefetch + per-layer KV cache)
4. Final RMSNorm (model.norm.weight via RMSNormOperator)
5. LM Head (lm_head.weight via LinearOperator -> logits)
6. Deterministic Greedy Decoding (argmax(logits))
7. Autoregressive Loop (prompt prefill + single-token decode)
"""
from __future__ import annotations

import logging
import struct
import time
from typing import Any, Sequence

from llmrt.device.buffer import DeviceBackend, DeviceBuffer
from llmrt.execution.multi_layer_decoder import MultiLayerIncrementalDecoder
from llmrt.execution.operators import LinearOperator, OperatorError, RMSNormOperator
from llmrt.memory.manager import MemoryManager
from llmrt.models.manifest import ModelManifest, TensorMetadata
from llmrt.models.materializer import TensorMaterializer
from llmrt.tokenizer.base import Tokenizer, TokenizerError
from llmrt.tokenizer.streaming import StreamingDetokenizer

logger = logging.getLogger(__name__)


class CausalLM:
    """End-to-end causal language model execution and generation runtime.

    Binds the storage, memory, device, decoder, and tokenizer tiers into a
    deterministic autoregressive generation path.
    """

    def __init__(
        self,
        manifest: ModelManifest,
        memory_manager: MemoryManager,
        tokenizer: Tokenizer | None = None,
        num_layers: int | None = None,
        hidden_dim: int | None = None,
        intermediate_dim: int | None = None,
        num_heads: int | None = None,
        head_dim: int | None = None,
        vocab_size: int | None = None,
        max_seq_len: int = 2048,
        eps: float = 1e-5,
        theta: float = 10000.0,
        enable_prefetch: bool = True,
        prefetch_lookahead: int = 2,
        kv_budget_bytes: int | None = None,
        block_size: int = 16,
        qkv_mode: str = "fused",
        policy: Any | None = None,
        execution_mode: str = "segmented",
        quantize_weights: bool = False,
        quant_bits: int = 4,
        quant_group_size: int = 64,
        enable_attention_sink: bool = False,
        sink_tokens: int = 4,
        sliding_window_size: int | None = None,
        quantize_kv: bool = False,
        kv_quant_bits: int = 8,
        kv_quant_group_size: int = 32,
    ) -> None:
        from llmrt.execution.policy import ExecutionPolicy, BackendMode
        from llmrt.models.lifecycle import TensorLifecycleTracker, TensorLifecycleState
        self.manifest = manifest
        self.memory_manager = memory_manager
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.eps = eps
        self.theta = theta
        self.enable_prefetch = enable_prefetch
        self.prefetch_lookahead = prefetch_lookahead
        self.kv_budget_bytes = kv_budget_bytes
        self.block_size = block_size
        self.qkv_mode = qkv_mode
        self.execution_mode = execution_mode
        self.quantize_weights = quantize_weights
        self.quant_bits = quant_bits
        self.quant_group_size = quant_group_size
        self.enable_attention_sink = enable_attention_sink
        self.sink_tokens = sink_tokens
        self.sliding_window_size = sliding_window_size
        self.quantize_kv = quantize_kv
        self.kv_quant_bits = kv_quant_bits
        self.kv_quant_group_size = kv_quant_group_size
        self.policy = policy or ExecutionPolicy(mode=BackendMode.RUNTIME_MLX)
        self.lifecycle_tracker = TensorLifecycleTracker()
        for t in manifest.tensors:
            self.lifecycle_tracker.register_tensor(t.name, getattr(t, "nbytes", 0))

        # Infer architecture parameters from config or arguments
        cfg_dict: dict[str, Any] = {}
        if manifest.config is not None:
            if hasattr(manifest.config, "to_dict"):
                cfg_dict = manifest.config.to_dict()
            elif isinstance(manifest.config, dict):
                cfg_dict = manifest.config

        self.num_layers = num_layers or cfg_dict.get("num_hidden_layers", 2)
        self.hidden_dim = hidden_dim or cfg_dict.get("hidden_size", 32)
        self.intermediate_dim = intermediate_dim or cfg_dict.get("intermediate_size", 64)
        self.num_heads = num_heads or cfg_dict.get("num_attention_heads", 2)
        self.num_kv_heads = cfg_dict.get("num_key_value_heads", self.num_heads)
        self.head_dim = head_dim or cfg_dict.get("head_dim") or (self.hidden_dim // self.num_heads)
        self.vocab_size = vocab_size or cfg_dict.get("vocab_size", 32)
        self.tie_word_embeddings = bool(cfg_dict.get("tie_word_embeddings", False))

        # Real RoPE configuration
        if "rope_theta" in cfg_dict and theta == 10000.0:
            self.theta = float(cfg_dict["rope_theta"])
        if "rms_norm_eps" in cfg_dict and eps == 1e-5:
            self.eps = float(cfg_dict["rms_norm_eps"])

        self.rope_traditional = cfg_dict.get("rope_traditional", None)
        if self.rope_traditional is None:
            arch = str(cfg_dict.get("architecture", "")).lower()
            mtype = str(cfg_dict.get("model_type", "")).lower()
            self.rope_traditional = False if ("llama" in arch or "llama" in mtype or "qwen" in arch or "mistral" in arch) else True

        # Build tensor metadata map
        self.tensor_meta: dict[str, TensorMetadata] = {
            t.name: t for t in manifest.tensors
        }

        # Validate mandatory M6 tensors exist
        def _find_candidate(candidates: list[str]) -> str | None:
            for c in candidates:
                if c in self.tensor_meta:
                    return c
            return None

        self.embed_tokens_name = _find_candidate([
            "model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
            "transformer.wte.weight",
            "embed_tokens.weight",
        ])
        if self.embed_tokens_name is None:
            raise OperatorError("Weight tensor 'model.embed_tokens.weight' not found in manifest")

        self.norm_name = _find_candidate([
            "model.norm.weight",
            "language_model.model.norm.weight",
            "transformer.ln_f.weight",
            "norm.weight",
        ])
        if self.norm_name is None:
            raise OperatorError("Weight tensor 'model.norm.weight' not found in manifest")

        self.lm_head_name = _find_candidate([
            "lm_head.weight",
            "language_model.lm_head.weight",
            "model.lm_head.weight",
        ])
        if self.lm_head_name is None and not self.tie_word_embeddings:
            raise OperatorError("Weight tensor 'lm_head.weight' not found in manifest")
        if self.lm_head_name is None and self.tie_word_embeddings:
            self.lm_head_name = self.embed_tokens_name

        # Underlying backend
        self._backend = (
            memory_manager.device.backend
            if memory_manager.device
            else None
        )

        # Operators
        self.op_rmsnorm = RMSNormOperator(eps=self.eps)
        self.op_linear = LinearOperator()

        # Multi-layer incremental decoder (M5 engine)
        self.multi_layer_decoder = MultiLayerIncrementalDecoder(
            num_layers=self.num_layers,
            manifest=manifest,
            memory_manager=memory_manager,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            max_seq_len=max_seq_len,
            eps=self.eps,
            theta=self.theta,
            enable_prefetch=enable_prefetch,
            prefetch_lookahead=prefetch_lookahead,
            rope_traditional=self.rope_traditional,
            kv_budget_bytes=self.kv_budget_bytes,
            block_size=self.block_size,
            qkv_mode=qkv_mode,
            execution_mode=execution_mode,
            quantize_weights=quantize_weights,
            quant_bits=quant_bits,
            quant_group_size=quant_group_size,
            enable_attention_sink=enable_attention_sink,
            sink_tokens=sink_tokens,
            sliding_window_size=sliding_window_size,
            quantize_kv=quantize_kv,
            kv_quant_bits=kv_quant_bits,
            kv_quant_group_size=kv_quant_group_size,
        )

        # Operational counters
        self.prefill_token_count: int = 0
        self.decode_token_count: int = 0
        self.total_generated_tokens: int = 0
        self.prefill_latency_s: float = 0.0
        self.decode_latency_s: float = 0.0
        self.last_generated_token_ids: list[int] = []
        self.last_speculative_engine: Any | None = None

        # Prompt prefix caching (Milestone 2)
        from llmrt.execution.prefix_cache import PromptPrefixCache
        self.prefix_cache = PromptPrefixCache(
            max_tokens=16384,
            min_reuse_tokens=16,
            kv_budget_bytes=self.kv_budget_bytes,
        )
        self.last_prefix_hit_tokens: int = 0
        self.last_prefix_prefilled_tokens: int = 0
        self.last_prefix_hit_ratio: float = 0.0
        self.total_prefix_hit_tokens: int = 0
        self.total_prefix_prefilled_tokens: int = 0

    # ------------------------------------------------------------------
    # Weight buffer retrieval
    # ------------------------------------------------------------------

    def _get_weight_buffer(self, tensor_name: str) -> DeviceBuffer:
        if tensor_name == "lm_head.weight" and tensor_name not in self.tensor_meta and self.tie_word_embeddings:
            tensor_name = "model.embed_tokens.weight"

        meta = self.tensor_meta.get(tensor_name)
        if meta is None:
            raise OperatorError(f"Weight tensor '{tensor_name}' not found in manifest")

        buf = self.memory_manager.get_device_buffer(tensor_name)
        backend = self._backend

        if self.lifecycle_tracker is not None:
            from llmrt.models.lifecycle import TensorLifecycleState
            self.lifecycle_tracker.transition(tensor_name, TensorLifecycleState.IN_USE)

        if hasattr(backend, "_mx") and backend is not None:
            import mlx.core as mx
            if not isinstance(buf.device_handle, mx.array) or tuple(buf.device_handle.shape) != tuple(meta.shape):
                raw_bytes = self.memory_manager.get(meta)
                mlx_arr = TensorMaterializer.to_mlx_array(meta, raw_bytes)
                buf.device_handle = mlx_arr
                buf.data = mlx_arr

            # Attach pre-quantized weight if scales exist
            if meta.dtype.upper() in ("U32", "UINT32", "U8", "UINT8") and tensor_name.endswith(".weight"):
                scales_name = tensor_name[:-7] + ".scales"
                biases_name = tensor_name[:-7] + ".biases"
                bias_name = tensor_name[:-7] + ".bias"
                s_meta = self.tensor_meta.get(scales_name)
                b_meta = self.tensor_meta.get(biases_name)
                add_bias_meta = self.tensor_meta.get(bias_name)
                if b_meta is None and add_bias_meta is not None:
                    if s_meta is not None and add_bias_meta.shape == s_meta.shape:
                        b_meta = add_bias_meta
                        add_bias_meta = None

                if s_meta is not None and getattr(buf, "quant_weight", None) is None:
                    s_raw = self.memory_manager.get(s_meta)
                    s_arr = TensorMaterializer.to_mlx_array(s_meta, s_raw)
                    b_arr = None
                    if b_meta is not None:
                        b_raw = self.memory_manager.get(b_meta)
                        b_arr = TensorMaterializer.to_mlx_array(b_meta, b_raw)
                    add_bias_arr = None
                    if add_bias_meta is not None:
                        add_raw = self.memory_manager.get(add_bias_meta)
                        add_bias_arr = TensorMaterializer.to_mlx_array(add_bias_meta, add_raw)

                    from llmrt.models.quantization import QuantizedWeight, resolve_quantization_meta
                    w_handle = buf.device_handle
                    if hasattr(w_handle, "dtype") and w_handle.dtype == mx.uint8:
                        w_handle = w_handle.view(mx.uint32)

                    eval_arrs = [w_handle, s_arr]
                    if b_arr is not None:
                        eval_arrs.append(b_arr)
                    if add_bias_arr is not None:
                        eval_arrs.append(add_bias_arr)
                    mx.eval(*eval_arrs)
                    if hasattr(mx, "synchronize"):
                        mx.synchronize()

                    q_group_size, q_bits, q_mode = resolve_quantization_meta(
                        tensor_name=tensor_name,
                        meta_shape=meta.shape,
                        meta_dtype=meta.dtype,
                        scales_shape=s_meta.shape,
                        manifest_config=self.manifest.config if self.manifest else None,
                    )
                    qw = QuantizedWeight(
                        weight=w_handle,
                        scales=s_arr,
                        biases=b_arr,
                        group_size=q_group_size,
                        bits=q_bits,
                        shape=meta.shape,
                        nbytes=buf.size_bytes + s_meta.nbytes + (b_meta.nbytes if b_meta else 0),
                        mode=q_mode,
                        additive_bias=add_bias_arr,
                    )
                    buf.is_quantized = True
                    buf.quant_weight = qw
        return buf

    # ------------------------------------------------------------------
    # Embedding lookup
    # ------------------------------------------------------------------

    def embed(self, token_ids: int | Sequence[int]) -> DeviceBuffer:
        """Embed one or more token IDs into a DeviceBuffer [seq_len, hidden_dim].

        Loads model.embed_tokens.weight through MemoryManager and extracts
        the specified token rows.
        """
        if isinstance(token_ids, int):
            ids = [token_ids]
        else:
            ids = list(token_ids)

        if not ids:
            raise ValueError("token_ids cannot be empty")

        for tid in ids:
            if not isinstance(tid, int):
                raise TypeError(f"Token ID must be int, got {type(tid).__name__}")
            if tid < 0 or tid >= self.vocab_size:
                raise ValueError(
                    f"Token ID {tid} out of vocabulary bounds [0, {self.vocab_size - 1}]"
                )

        embed_buf = self._get_weight_buffer(self.embed_tokens_name)
        backend = self._backend

        if hasattr(backend, "_mx") and backend is not None:
            import mlx.core as mx
            emb_w = embed_buf.device_handle  # [vocab_size, hidden_dim]
            embed_pfx = self.embed_tokens_name[:-7] if self.embed_tokens_name.endswith(".weight") else self.embed_tokens_name
            scales_key = f"{embed_pfx}.scales"
            biases_key = f"{embed_pfx}.biases"
            # Check if embedding weights are pre-quantized (scales & biases exist)
            if scales_key in self.tensor_meta:
                scales_buf = self._get_weight_buffer(scales_key)
                biases_buf = self._get_weight_buffer(biases_key)
                emb_s = scales_buf.device_handle
                emb_b = biases_buf.device_handle
                if len(ids) == 1:
                    sub_w = emb_w[ids[0] : ids[0] + 1, :]
                    sub_s = emb_s[ids[0] : ids[0] + 1, :]
                    sub_b = emb_b[ids[0] : ids[0] + 1, :]
                else:
                    arr_ids = mx.array(ids)
                    sub_w = emb_w[arr_ids, :]
                    sub_s = emb_s[arr_ids, :]
                    sub_b = emb_b[arr_ids, :]

                if hasattr(sub_w, "dtype") and sub_w.dtype == mx.uint8:
                    sub_w = sub_w.view(mx.uint32)

                group_size = 64
                in_feat = sub_s.shape[-1] * group_size
                meta = self.tensor_meta[self.embed_tokens_name]
                elem_bytes = 4 if "32" in meta.dtype.upper() else 1
                packed_bytes = meta.shape[-1] * elem_bytes
                q_bits = int(round((packed_bytes * 8) / in_feat)) if in_feat > 0 else 4
                row = mx.dequantize(sub_w, sub_s, sub_b, group_size=group_size, bits=q_bits)
            else:
                if len(ids) == 1:
                    row = emb_w[ids[0] : ids[0] + 1, :]
                else:
                    row = emb_w[mx.array(ids), :]
            mx.eval(row)
            return DeviceBuffer(
                tensor_name=f"embed_{ids[0]}_{len(ids)}",
                size_bytes=row.nbytes,
                data=row,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=row,
            )
        else:
            # Fallback path for simulated backend
            raw = self.memory_manager.get(self.tensor_meta[self.embed_tokens_name])
            # Unpack float32 matrix
            floats = struct.unpack(f"{self.vocab_size * self.hidden_dim}f", raw)
            res_floats = []
            for tid in ids:
                res_floats.extend(floats[tid * self.hidden_dim : (tid + 1) * self.hidden_dim])
            res_bytes = struct.pack(f"{len(res_floats)}f", *res_floats)
            return backend.transfer_to_device(f"embed_{ids[0]}", res_bytes)

    # ------------------------------------------------------------------
    # Final RMSNorm and LM Head
    # ------------------------------------------------------------------

    def compute_logits(self, hidden_buf: DeviceBuffer) -> DeviceBuffer:
        """Compute logits from hidden states: logits = RMSNorm(hidden) @ lm_head.T

        Parameters
        ----------
        hidden_buf : DeviceBuffer
            Shape [seq_len, hidden_dim] (typically [1, hidden_dim] for last token).

        Returns
        -------
        DeviceBuffer
            Logits of shape [seq_len, vocab_size].
        """
        backend = self._backend
        # 1. Final RMSNorm
        norm_buf = self._get_weight_buffer(self.norm_name)
        normed = self.op_rmsnorm.forward([hidden_buf, norm_buf], backend, eps=self.eps)

        # 2. LM Head projection
        head_buf = self._get_weight_buffer(self.lm_head_name)
        logits = self.op_linear.forward([normed, head_buf], backend)
        return logits

    # ------------------------------------------------------------------
    # Greedy argmax
    # ------------------------------------------------------------------

    def sample_greedy(
        self,
        logits_buf: DeviceBuffer,
        repetition_penalty: float = 1.0,
        history: Sequence[int] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> int:
        """Token selection via greedy argmax or temperature / top-p / top-k sampling with repetition penalty."""
        backend = self._backend
        if hasattr(backend, "_mx") and backend is not None:
            import mlx.core as mx
            arr = logits_buf.device_handle
            # arr shape is [seq_len, vocab_size] -> take last row
            if len(arr.shape) == 2:
                last_row = arr[-1]
            else:
                last_row = arr

            if history and len(history) >= 2:
                recent_window = history[-128:]
                last_tok = recent_window[-1]
                # 1. 2-gram cycle breaker: ban any token that already followed last_tok >= 2 times
                following = [recent_window[i + 1] for i in range(len(recent_window) - 1) if recent_window[i] == last_tok]
                from collections import Counter
                banned = [tid for tid, cnt in Counter(following).items() if cnt >= 2 and 0 <= tid < last_row.shape[0]]
                if banned:
                    banned_arr = mx.array(banned, dtype=mx.int32)
                    last_row[banned_arr] = float("-inf")

                # 2. Frequency-scaled repetition penalty
                if repetition_penalty != 1.0:
                    counts = Counter(recent_window)
                    valid_items = [(tid, cnt) for tid, cnt in counts.items() if 0 <= tid < last_row.shape[0] and tid not in banned]
                    if valid_items:
                        tids_arr = mx.array([item[0] for item in valid_items], dtype=mx.int32)
                        pens_arr = mx.array([repetition_penalty ** min(item[1], 4) for item in valid_items], dtype=mx.float32)
                        vals = last_row[tids_arr]
                        penalized = mx.where(vals > 0, vals / pens_arr, vals * pens_arr)
                        last_row[tids_arr] = penalized

            if temperature > 0.0:
                scaled_logits = last_row / temperature
                if top_k > 0 and top_k < scaled_logits.shape[0]:
                    topk_indices = mx.argpartition(scaled_logits, -top_k)[-top_k:]
                    mask = mx.full(scaled_logits.shape, float("-inf"))
                    mask[topk_indices] = scaled_logits[topk_indices]
                    scaled_logits = mask
                best_idx = mx.random.categorical(scaled_logits).item()
            else:
                best_idx = mx.argmax(last_row).item()
            return int(best_idx)
        else:
            raw = backend.transfer_to_host(logits_buf)
            fl = list(struct.unpack(f"{len(raw)//4}f", raw))
            # Take last vocab_size slice
            last_logits = fl[-self.vocab_size :]
            if history and len(history) >= 2:
                recent_window = history[-128:]
                last_tok = recent_window[-1]
                from collections import Counter
                following = [recent_window[i + 1] for i in range(len(recent_window) - 1) if recent_window[i] == last_tok]
                banned_set = {tid for tid, cnt in Counter(following).items() if cnt >= 2 and 0 <= tid < len(last_logits)}
                for tid in banned_set:
                    last_logits[tid] = float("-inf")

                if repetition_penalty != 1.0:
                    counts = Counter(recent_window)
                    for tid, cnt in counts.items():
                        if 0 <= tid < len(last_logits) and tid not in banned_set:
                            pen = repetition_penalty ** min(cnt, 4)
                            val = last_logits[tid]
                            last_logits[tid] = val / pen if val > 0 else val * pen
            return max(range(len(last_logits)), key=lambda i: last_logits[i])

    # ------------------------------------------------------------------
    # Phase A: Prompt Prefill (Sequential vs Batched / Chunked)
    # ------------------------------------------------------------------

    def prefill(self, prompt_token_ids: Sequence[int]) -> DeviceBuffer:
        """Process complete prompt sequence using sequential steps (M6/M7 baseline path).

        Returns hidden state for the final prompt position.
        """
        if not prompt_token_ids:
            raise ValueError("prompt_token_ids cannot be empty")

        t0 = time.perf_counter()
        last_h: DeviceBuffer | None = None

        for t in prompt_token_ids:
            x_buf = self.embed(t)
            last_h, _ = self.multi_layer_decoder.step(x_buf, self._backend)
            self.prefill_token_count += 1

        self.prefill_latency_s += time.perf_counter() - t0
        assert last_h is not None
        return last_h

    def prefill_batch(
        self,
        prompt_token_ids: Sequence[int],
        chunk_size: int | None = None,
    ) -> DeviceBuffer:
        """Process complete prompt sequence using batched matrix prefill (M9 accelerated path).

        Splits prompt into chunks of size `chunk_size` (default 128), executes
        batched GEMM projections and causal paged attention across layers, and
        returns the hidden state for the final prompt position.
        """
        if not prompt_token_ids:
            raise ValueError("prompt_token_ids cannot be empty")

        t0 = time.perf_counter()
        ids = list(prompt_token_ids)
        total_tokens = len(ids)

        active_chunk_size = chunk_size if chunk_size is not None else getattr(self, "prefill_chunk_size", 128)
        if active_chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {active_chunk_size}")

        last_h: DeviceBuffer | None = None
        offset = 0

        while offset < total_tokens:
            chunk_ids = ids[offset : offset + active_chunk_size]
            x_chunk_buf = self.embed(chunk_ids)  # [chunk_len, hidden_dim]
            chunk_h, _ = self.multi_layer_decoder.forward_chunk(x_chunk_buf, self._backend)
            last_h = chunk_h
            self.prefill_token_count += len(chunk_ids)
            offset += len(chunk_ids)

        self.prefill_latency_s += time.perf_counter() - t0
        assert last_h is not None

        # Extract only the last token hidden state: [1, hidden_dim]
        import mlx.core as mx
        last_h_arr = last_h.device_handle
        if last_h_arr.ndim == 2 and last_h_arr.shape[0] > 1:
            fin_row = last_h_arr[-1:, :]
            mx.eval(fin_row)
            return DeviceBuffer(
                tensor_name="prefill_batch_final_h",
                size_bytes=fin_row.nbytes,
                data=fin_row,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=fin_row,
            )
        return last_h

    # ------------------------------------------------------------------
    # Phase B: Single-token Decode Step
    # ------------------------------------------------------------------

    def decode_step(
        self,
        token_id: int,
        repetition_penalty: float = 1.0,
        history: Sequence[int] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> tuple[int, DeviceBuffer]:
        """Perform one incremental decode step for token_id.

        Appends to KV cache, computes logits, returns (next_token_id, logits_buf).
        """
        t0 = time.perf_counter()
        x_buf = self.embed(token_id)
        h, _ = self.multi_layer_decoder.step(x_buf, self._backend)
        logits_buf = self.compute_logits(h)
        next_token = self.sample_greedy(
            logits_buf,
            repetition_penalty=repetition_penalty,
            history=history,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

        self.decode_token_count += 1
        self.decode_latency_s += time.perf_counter() - t0
        return next_token, logits_buf

    # ------------------------------------------------------------------
    # Autoregressive Generation Loop
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str | Sequence[int],
        max_new_tokens: int = 16,
        eos_token_id: int | None = None,
        add_bos: bool = True,
        use_batched_prefill: bool = False,
        chunk_size: int | None = None,
        repetition_penalty: float = 1.0,
        use_prefix_cache: bool = True,
    ) -> list[int]:
        """Generate tokens autoregressively from a prompt.

        Parameters
        ----------
        prompt : str | Sequence[int]
            Input prompt as text (requires tokenizer) or token IDs.
        max_new_tokens : int
            Maximum number of new tokens to generate.
        eos_token_id : int | None
            Stop generation if this token ID is produced. Defaults to tokenizer.eos_token_id.
        add_bos : bool
            Whether to add BOS token to prompt if prompt is a string.
        use_batched_prefill : bool
            If True, uses M9 batched matrix prefill. If False, uses M6/M7/M8 sequential prefill.
        chunk_size : int | None
            Chunk size for batched prefill (default 128).
        repetition_penalty : float
            Repetition penalty factor (default 1.0 = disabled).
        use_prefix_cache : bool
            Whether to reuse KV cache states for prompt prefixes (default True).

        Returns
        -------
        list[int]
            List of generated token IDs (excluding prompt).
        """
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

        # Resolve prompt token IDs
        if isinstance(prompt, str):
            if not self.tokenizer:
                raise ValueError("Tokenizer required when passing string prompt to generate()")
            if not prompt.strip():
                raise ValueError("Prompt text cannot be empty")
            prompt_ids = self.tokenizer.encode(prompt, add_bos=add_bos)
        else:
            prompt_ids = list(prompt)

        if not prompt_ids:
            raise ValueError("Prompt token sequence cannot be empty")

        if max_new_tokens == 0:
            return []

        stop_eos = (
            eos_token_id
            if eos_token_id is not None
            else (self.tokenizer.eos_token_id if self.tokenizer else 1)
        )
        stop_set: set[int] = (
            set(stop_eos)
            if isinstance(stop_eos, (list, tuple, set))
            else {stop_eos}
        )
        if self.manifest and self.manifest.config:
            cfg_eos_ids = getattr(self.manifest.config, "eos_token_ids", None)
            if cfg_eos_ids:
                stop_set.update(cfg_eos_ids)

        if self.tokenizer is not None and eos_token_id is None:
            for eos_str in (
                "<|endoftext|>", "<|end_of_text|>", "<|im_end|>", "<|eot_id|>", "</s>",
                "<|user|>", "<|observation|>", "<|developer|>"
            ):
                try:
                    tok_ids = self.tokenizer.encode(eos_str, add_bos=False)
                    if len(tok_ids) == 1:
                        stop_set.add(tok_ids[0])
                except Exception:
                    pass

        # Phase A: Prompt Prefill with Prefix Reuse
        pfx_hit = 0
        N = len(prompt_ids)
        if use_prefix_cache and hasattr(self, "prefix_cache") and self.prefix_cache is not None:
            P = self.prefix_cache.match_prefix(prompt_ids)
            if P >= self.prefix_cache.min_reuse_tokens:
                capped_P = min(P, N - 1)
                if self.prefix_cache.restore_decoder_state(self.multi_layer_decoder, capped_P, prompt_ids):
                    pfx_hit = capped_P

        if pfx_hit > 0:
            suffix_ids = prompt_ids[pfx_hit:]
            if use_batched_prefill:
                h_last = self.prefill_batch(suffix_ids, chunk_size=chunk_size)
            else:
                h_last = self.prefill(suffix_ids)
            self.last_prefix_hit_tokens = pfx_hit
            self.last_prefix_prefilled_tokens = N - pfx_hit
            self.last_prefix_hit_ratio = pfx_hit / N
            self.total_prefix_hit_tokens += pfx_hit
            self.total_prefix_prefilled_tokens += (N - pfx_hit)
        else:
            self.reset()
            if use_batched_prefill:
                h_last = self.prefill_batch(prompt_ids, chunk_size=chunk_size)
            else:
                h_last = self.prefill(prompt_ids)
            self.last_prefix_hit_tokens = 0
            self.last_prefix_prefilled_tokens = N
            self.last_prefix_hit_ratio = 0.0
            self.total_prefix_prefilled_tokens += N

        first_logits = self.compute_logits(h_last)
        first_token = self.sample_greedy(first_logits, repetition_penalty=repetition_penalty, history=prompt_ids)

        generated_ids: list[int] = [first_token]
        if first_token in stop_set or max_new_tokens == 1:
            # Step the final token so cache length == P + G
            x_fin = self.embed(first_token)
            self.multi_layer_decoder.step(x_fin, self._backend)
            self.last_generated_token_ids = list(generated_ids)
            self.total_generated_tokens += len(generated_ids)
            if use_prefix_cache and hasattr(self, "prefix_cache") and self.prefix_cache is not None:
                try:
                    snaps = [
                        (dec.kv_cache._k, dec.kv_cache._v)
                        for dec in self.multi_layer_decoder._decoders
                        if dec.kv_cache is not None and dec.kv_cache._k is not None
                    ]
                except Exception:
                    snaps = None
                self.prefix_cache.update(prompt_ids, generated_ids, kv_snapshots=snaps)
            return generated_ids

        # Phase B: Decode loop
        curr_token = first_token
        while len(generated_ids) < max_new_tokens:
            next_token, _ = self.decode_step(curr_token, repetition_penalty=repetition_penalty, history=prompt_ids + generated_ids)
            generated_ids.append(next_token)
            if next_token in stop_set:
                # Step the final EOS token so cache length reflects all generated tokens
                x_eos = self.embed(next_token)
                self.multi_layer_decoder.step(x_eos, self._backend)
                break
            curr_token = next_token

        # If loop reached max_new_tokens without hitting EOS, step the last token
        if len(generated_ids) == max_new_tokens and generated_ids[-1] not in stop_set:
            x_last = self.embed(generated_ids[-1])
            self.multi_layer_decoder.step(x_last, self._backend)

        self.last_generated_token_ids = list(generated_ids)
        self.total_generated_tokens += len(generated_ids)

        if use_prefix_cache and hasattr(self, "prefix_cache") and self.prefix_cache is not None:
            actual_len = self.multi_layer_decoder.step_count
            valid_seq = (prompt_ids + generated_ids)[:actual_len]
            if len(valid_seq) >= len(prompt_ids):
                reg_prompt = prompt_ids
                reg_gen = valid_seq[len(prompt_ids):]
            else:
                reg_prompt = valid_seq
                reg_gen = []
            try:
                snaps = [
                    (dec.kv_cache._k[:, :actual_len, :], dec.kv_cache._v[:, :actual_len, :])
                    for dec in self.multi_layer_decoder._decoders
                    if dec.kv_cache is not None and dec.kv_cache._k is not None
                ]
            except Exception:
                snaps = None
            self.prefix_cache.update(reg_prompt, reg_gen, kv_snapshots=snaps)

        return generated_ids

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 16,
        skip_special: bool = False,
        add_bos: bool = True,
    ) -> str:
        """Convenience method: generate text from a string prompt."""
        if not self.tokenizer:
            raise ValueError("Tokenizer required for generate_text()")
        gen_ids = self.generate(prompt, max_new_tokens=max_new_tokens, add_bos=add_bos)
        return self.tokenizer.decode(gen_ids, skip_special=skip_special)

    def generate_stream(
        self,
        prompt: str | Sequence[int],
        max_new_tokens: int = 64,
        eos_token_id: int | None = None,
        add_bos: bool = True,
        use_batched_prefill: bool = True,
        chunk_size: int | None = None,
        repetition_penalty: float = 1.0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        use_prefix_cache: bool = True,
    ):
        """Generate tokens autoregressively, yielding each decoded text token in real-time."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

        if isinstance(prompt, str):
            if not self.tokenizer:
                raise ValueError("Tokenizer required when passing string prompt to generate_stream()")
            if not prompt.strip():
                raise ValueError("Prompt text cannot be empty")
            prompt_ids = self.tokenizer.encode(prompt, add_bos=add_bos)
        else:
            prompt_ids = list(prompt)

        if not prompt_ids or max_new_tokens == 0:
            return

        stop_eos = (
            eos_token_id
            if eos_token_id is not None
            else (self.tokenizer.eos_token_id if self.tokenizer else 1)
        )
        stop_set: set[int] = (
            set(stop_eos)
            if isinstance(stop_eos, (list, tuple, set))
            else {stop_eos}
        )
        if self.manifest and self.manifest.config:
            cfg_eos_ids = getattr(self.manifest.config, "eos_token_ids", None)
            if cfg_eos_ids:
                stop_set.update(cfg_eos_ids)

        if self.tokenizer is not None and eos_token_id is None:
            for eos_str in (
                "<|endoftext|>", "<|end_of_text|>", "<|im_end|>", "<|eot_id|>", "</s>",
                "<|user|>", "<|observation|>", "<|developer|>"
            ):
                try:
                    tok_ids = self.tokenizer.encode(eos_str, add_bos=False)
                    if len(tok_ids) == 1:
                        stop_set.add(tok_ids[0])
                except Exception:
                    pass

        # Phase A: Prompt Prefill with Prefix Reuse
        pfx_hit = 0
        N = len(prompt_ids)
        if use_prefix_cache and hasattr(self, "prefix_cache") and self.prefix_cache is not None:
            P = self.prefix_cache.match_prefix(prompt_ids)
            if P >= self.prefix_cache.min_reuse_tokens:
                capped_P = min(P, N - 1)
                if self.prefix_cache.restore_decoder_state(self.multi_layer_decoder, capped_P, prompt_ids):
                    pfx_hit = capped_P

        if pfx_hit > 0:
            suffix_ids = prompt_ids[pfx_hit:]
            if use_batched_prefill:
                h_last = self.prefill_batch(suffix_ids, chunk_size=chunk_size)
            else:
                h_last = self.prefill(suffix_ids)
            self.last_prefix_hit_tokens = pfx_hit
            self.last_prefix_prefilled_tokens = N - pfx_hit
            self.last_prefix_hit_ratio = pfx_hit / N
            self.total_prefix_hit_tokens += pfx_hit
            self.total_prefix_prefilled_tokens += (N - pfx_hit)
        else:
            self.reset()
            if use_batched_prefill:
                h_last = self.prefill_batch(prompt_ids, chunk_size=chunk_size)
            else:
                h_last = self.prefill(prompt_ids)
            self.last_prefix_hit_tokens = 0
            self.last_prefix_prefilled_tokens = N
            self.last_prefix_hit_ratio = 0.0
            self.total_prefix_prefilled_tokens += N

        first_logits = self.compute_logits(h_last)
        first_token = self.sample_greedy(
            first_logits,
            repetition_penalty=repetition_penalty,
            history=prompt_ids,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

        detok = StreamingDetokenizer(self.tokenizer)
        generated_ids: list[int] = [first_token]
        try:
            if first_token in stop_set or max_new_tokens == 1:
                x_fin = self.embed(first_token)
                self.multi_layer_decoder.step(x_fin, self._backend)
                self.last_generated_token_ids = list(generated_ids)
                self.total_generated_tokens += 1
                if first_token not in stop_set:
                    chunk = detok.add_token(first_token)
                    fin = detok.finalize()
                    out = (chunk or "") + (fin or "")
                    if out:
                        yield out
                return

            chunk = detok.add_token(first_token)
            if chunk:
                yield chunk

            curr_token = first_token
            while len(generated_ids) < max_new_tokens:
                next_token, _ = self.decode_step(
                    curr_token,
                    repetition_penalty=repetition_penalty,
                    history=prompt_ids + generated_ids,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                )
                generated_ids.append(next_token)
                if next_token in stop_set:
                    x_eos = self.embed(next_token)
                    self.multi_layer_decoder.step(x_eos, self._backend)
                    break
                chunk = detok.add_token(next_token)
                if chunk:
                    yield chunk
                curr_token = next_token

            final_chunk = detok.finalize()
            if final_chunk:
                yield final_chunk

            if len(generated_ids) == max_new_tokens and generated_ids[-1] not in stop_set:
                x_last = self.embed(generated_ids[-1])
                self.multi_layer_decoder.step(x_last, self._backend)

            self.last_generated_token_ids = list(generated_ids)
            self.total_generated_tokens += len(generated_ids)
        finally:
            if use_prefix_cache and hasattr(self, "prefix_cache") and self.prefix_cache is not None:
                actual_len = self.multi_layer_decoder.step_count
                valid_seq = (prompt_ids + generated_ids)[:actual_len]
                if len(valid_seq) >= len(prompt_ids):
                    reg_prompt = prompt_ids
                    reg_gen = valid_seq[len(prompt_ids):]
                else:
                    reg_prompt = valid_seq
                    reg_gen = []
                try:
                    snaps = [
                        (dec.kv_cache._k[:, :actual_len, :], dec.kv_cache._v[:, :actual_len, :])
                        for dec in self.multi_layer_decoder._decoders
                        if dec.kv_cache is not None and dec.kv_cache._k is not None
                    ]
                except Exception:
                    snaps = None
                self.prefix_cache.update(reg_prompt, reg_gen, kv_snapshots=snaps)

    def generate_speculative_stream(
        self,
        prompt: str | Sequence[int],
        max_new_tokens: int = 64,
        draft_k: int = 4,
        speculative_mode: str = "prompt_lookup",
        draft_model: Any | None = None,
        eos_token_id: int | None = None,
        add_bos: bool = True,
        use_prefix_cache: bool = True,
    ):
        """Autoregressively generate tokens accelerated by speculative decoding, yielding tokens in real time."""
        from llmrt.execution.speculative import SpeculativeConfig, SpeculativeEngine

        if isinstance(prompt, str):
            if not self.tokenizer:
                raise ValueError("Tokenizer required when passing string prompt to generate_speculative_stream()")
            if not prompt.strip():
                raise ValueError("Prompt text cannot be empty")
            prompt_ids = self.tokenizer.encode(prompt, add_bos=add_bos)
        else:
            prompt_ids = list(prompt)

        if not prompt_ids or max_new_tokens == 0:
            return

        stop_eos = (
            eos_token_id
            if eos_token_id is not None
            else (self.tokenizer.eos_token_id if self.tokenizer else 1)
        )
        stop_set: set[int] = (
            set(stop_eos)
            if isinstance(stop_eos, (list, tuple, set))
            else {stop_eos}
        )

        pfx_hit = 0
        N = len(prompt_ids)
        if use_prefix_cache and hasattr(self, "prefix_cache") and self.prefix_cache is not None:
            P = self.prefix_cache.match_prefix(prompt_ids)
            if P >= self.prefix_cache.min_reuse_tokens:
                capped_P = min(P, N - 1)
                if self.prefix_cache.restore_decoder_state(self.multi_layer_decoder, capped_P, prompt_ids):
                    pfx_hit = capped_P

        if pfx_hit > 0:
            h_last = self.prefill_batch(prompt_ids[pfx_hit:])
            self.last_prefix_hit_tokens = pfx_hit
            self.last_prefix_prefilled_tokens = N - pfx_hit
            self.last_prefix_hit_ratio = pfx_hit / N
            self.total_prefix_hit_tokens += pfx_hit
            self.total_prefix_prefilled_tokens += (N - pfx_hit)
        else:
            self.reset()
            h_last = self.prefill_batch(prompt_ids)
            self.last_prefix_hit_tokens = 0
            self.last_prefix_prefilled_tokens = N
            self.last_prefix_hit_ratio = 0.0
            self.total_prefix_prefilled_tokens += N

        first_logits = self.compute_logits(h_last)
        first_token = self.sample_greedy(first_logits)

        detok = StreamingDetokenizer(self.tokenizer)
        generated_ids: list[int] = [first_token]
        try:
            if first_token in stop_set or max_new_tokens == 1:
                x_fin = self.embed(first_token)
                self.multi_layer_decoder.step(x_fin, self._backend)
                self.last_generated_token_ids = list(generated_ids)
                self.total_generated_tokens += 1
                if first_token not in stop_set:
                    chunk = detok.add_token(first_token)
                    fin = detok.finalize()
                    out = (chunk or "") + (fin or "")
                    if out:
                        yield out
                return

            chunk = detok.add_token(first_token)
            if chunk:
                yield chunk

            spec_cfg = SpeculativeConfig(draft_k=draft_k, mode=speculative_mode)
            spec_engine = SpeculativeEngine(
                target_model=self,
                config=spec_cfg,
                draft_model=draft_model,
            )
            self.last_speculative_engine = spec_engine

            full_sequence = prompt_ids + generated_ids

            while len(generated_ids) < max_new_tokens:
                remaining = max_new_tokens - len(generated_ids)
                candidates = spec_engine.propose_draft(full_sequence)
                if remaining < len(candidates):
                    candidates = candidates[:remaining]

                step_res = spec_engine.verify_step(full_sequence, candidates, eos_token_id=stop_set)

                for tok in step_res.accepted_tokens:
                    generated_ids.append(tok)
                    full_sequence.append(tok)
                    if tok in stop_set:
                        break
                    chunk = detok.add_token(tok)
                    if chunk:
                        yield chunk
                    if len(generated_ids) >= max_new_tokens:
                        break

                if generated_ids[-1] in stop_set or len(generated_ids) >= max_new_tokens:
                    break

                if step_res.bonus_token is not None and len(generated_ids) < max_new_tokens:
                    b_tok = step_res.bonus_token
                    generated_ids.append(b_tok)
                    full_sequence.append(b_tok)
                    if b_tok in stop_set:
                        break
                    chunk = detok.add_token(b_tok)
                    if chunk:
                        yield chunk
                    if b_tok == stop_eos:
                        break

            final_chunk = detok.finalize()
            if final_chunk:
                yield final_chunk

            # Ensure any remaining emitted tokens in generated_ids are stepped into multi_layer_decoder
            # so the KV cache matches the full sequence (prompt_ids + generated_ids)
            curr_step = self.multi_layer_decoder.step_count
            total_expected = len(prompt_ids) + len(generated_ids)
            if curr_step < total_expected:
                missing_tokens = (prompt_ids + generated_ids)[curr_step:total_expected]
                for m_tok in missing_tokens:
                    x_m = self.embed(m_tok)
                    self.multi_layer_decoder.step(x_m, self._backend)

            self.last_generated_token_ids = list(generated_ids)
            self.total_generated_tokens += len(generated_ids)
        finally:
            if use_prefix_cache and hasattr(self, "prefix_cache") and self.prefix_cache is not None:
                actual_len = self.multi_layer_decoder.step_count
                valid_seq = (prompt_ids + generated_ids)[:actual_len]
                if len(valid_seq) >= len(prompt_ids):
                    reg_prompt = prompt_ids
                    reg_gen = valid_seq[len(prompt_ids):]
                else:
                    reg_prompt = valid_seq
                    reg_gen = []
                try:
                    snaps = [
                        (dec.kv_cache._k[:, :actual_len, :], dec.kv_cache._v[:, :actual_len, :])
                        for dec in self.multi_layer_decoder._decoders
                        if dec.kv_cache is not None and dec.kv_cache._k is not None
                    ]
                except Exception:
                    snaps = None
                self.prefix_cache.update(reg_prompt, reg_gen, kv_snapshots=snaps)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset KV caches and operational counters for a new generation."""
        self.multi_layer_decoder.reset()
        if hasattr(self, "prefix_cache") and self.prefix_cache is not None:
            self.prefix_cache.active_prefix_tokens = ()
        self.prefill_token_count = 0
        self.decode_token_count = 0
        self.prefill_latency_s = 0.0
        self.decode_latency_s = 0.0

    def clear_prefix_cache(self) -> None:
        """Explicitly clear all prompt prefix cache state."""
        if hasattr(self, "prefix_cache") and self.prefix_cache is not None:
            self.prefix_cache.clear()

    # ------------------------------------------------------------------
    # Telemetry and introspection
    # ------------------------------------------------------------------

    @property
    def decoder(self) -> MultiLayerIncrementalDecoder:
        return self.multi_layer_decoder

    @property
    def kv_caches(self) -> list[KVCache | None]:
        return self.multi_layer_decoder.kv_caches

    @property
    def total_k_proj_calls(self) -> int:
        return self.multi_layer_decoder.total_k_proj_calls

    @property
    def total_v_proj_calls(self) -> int:
        return self.multi_layer_decoder.total_v_proj_calls

    @property
    def total_kv_bytes(self) -> int:
        return self.multi_layer_decoder.total_kv_bytes

    @property
    def device_ops(self) -> int:
        return self.multi_layer_decoder.total_device_ops

    @property
    def cpu_fallback_count(self) -> int:
        backend_fb = getattr(self._backend, "cpu_fallback_count", 0)
        return backend_fb + self.multi_layer_decoder.cpu_fallback_count

    def layer_stats(self, layer_idx: int) -> dict[str, Any]:
        return self.multi_layer_decoder.layer_stats(layer_idx)

    def all_layer_stats(self) -> list[dict[str, Any]]:
        return self.multi_layer_decoder.all_layer_stats()

    @property
    def kv_stats(self) -> dict[str, Any]:
        return self.multi_layer_decoder.kv_stats

    @property
    def memory_stats(self) -> dict[str, Any]:
        dev_stats = {}
        if self.memory_manager.device is not None and hasattr(self.memory_manager.device, "cache"):
            dev_stats = self.memory_manager.device.cache.stats().to_dict()

        kv_s = self.kv_stats
        weight_resident = dev_stats.get("used_bytes", 0)
        kv_resident = kv_s.get("kv_resident_bytes", 0)
        kv_pending_reload = kv_s.get("kv_pending_reload_bytes", 0)
        kv_pending_evict = kv_s.get("kv_pending_evict_bytes", 0)
        kv_inflight = kv_s.get("kv_transfer_inflight_bytes", 0)

        weight_inflight = 0
        if self.memory_manager.device is not None and hasattr(self.memory_manager.device, "_in_flight"):
            weight_inflight = len(self.memory_manager.device._in_flight)

        total_resident = weight_resident + kv_resident
        device_budget = self.memory_manager.device.capacity_bytes if self.memory_manager.device else 0

        lifecycle_summary = self.lifecycle_tracker.summary() if self.lifecycle_tracker else {}
        pipeline_stats = (
            self.multi_layer_decoder.pipeline_scheduler.stats
            if self.multi_layer_decoder.pipeline_scheduler is not None
            else {}
        )

        return {
            "policy_mode": self.policy.mode.value if self.policy else "unknown",
            "weights_resident_bytes": weight_resident,
            "weights_transfer_inflight_count": weight_inflight,
            "kv_resident_bytes": kv_resident,
            "kv_pending_reload_bytes": kv_pending_reload,
            "kv_pending_evict_bytes": kv_pending_evict,
            "kv_transfer_inflight_bytes": kv_inflight,
            "kv_peak_inflight_bytes": kv_s.get("kv_peak_inflight_bytes", 0),
            "total_resident_bytes": total_resident,
            "weights_capacity_bytes": device_budget,
            "kv_budget_bytes": self.kv_budget_bytes,
            "device_memory_stats": dev_stats,
            "kv_stats": kv_s,
            "pipeline_stats": pipeline_stats,
            "lifecycle_summary": lifecycle_summary,
        }

    def close(self) -> None:
        """Release all model weights, KV caches, decoders, and underlying device/file stores."""
        if hasattr(self, "multi_layer_decoder") and self.multi_layer_decoder:
            ps = getattr(self.multi_layer_decoder, "pipeline_scheduler", None)
            if ps is not None:
                try:
                    ps.close()
                except Exception:
                    pass
            for dec in getattr(self.multi_layer_decoder, "_decoders", []):
                if hasattr(dec, "expert_cache") and dec.expert_cache:
                    try:
                        dec.expert_cache.clear()
                    except Exception:
                        pass
                if hasattr(dec, "kv_cache") and dec.kv_cache:
                    try:
                        dec.kv_cache.reset()
                    except Exception:
                        pass
        if hasattr(self, "memory_manager") and self.memory_manager:
            dev = getattr(self.memory_manager, "device", None)
            if dev is not None:
                try:
                    if hasattr(dev, "cache") and dev.cache:
                        dev.cache.clear()
                    dev.close()
                except Exception:
                    pass
            store = getattr(self.memory_manager, "store", None)
            if store is not None:
                try:
                    store.close()
                except Exception:
                    pass

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        device_capacity_bytes: int = 1024 * 1024 * 1024,
        ram_capacity_bytes: int = 2 * 1024 * 1024 * 1024,
        max_seq_len: int = 2048,
        enable_prefetch: bool = True,
        prefetch_lookahead: int = 2,
        kv_budget_bytes: int | None = None,
        block_size: int = 16,
        qkv_mode: str | None = None,
        policy: Any | None = None,
        backend_mode: str | None = None,
        execution_mode: str = "segmented",
        quantize_weights: bool = False,
        quant_bits: int = 4,
        quant_group_size: int = 64,
        enable_attention_sink: bool = False,
        sink_tokens: int = 4,
        sliding_window_size: int | None = None,
        quantize_kv: bool = False,
        kv_quant_bits: int = 8,
        kv_quant_group_size: int = 32,
    ) -> CausalLM:
        """Construct CausalLM from a real pretrained model directory.

        Loads:
        - Safetensors metadata (header-only, zero payload in RAM)
        - ModelConfig from config.json
        - HFTokenizer from tokenizer.json
        - AsyncTensorStore + MemoryManager + AppleSiliconDeviceBackend (or MetalExecutionBackend)
        - PackedWeightRegistry auto-registers all QKV projection weights
        """
        from pathlib import Path
        from llmrt.models.safetensors_parser import SafetensorsParser
        from llmrt.storage.async_tensor_store import AsyncTensorStore
        from llmrt.device.apple import AppleSiliconDeviceBackend
        from llmrt.device.metal import MetalExecutionBackend
        from llmrt.device.manager import DeviceMemoryManager
        from llmrt.memory.manager import MemoryManager
        from llmrt.tokenizer.hf_tokenizer import HFTokenizer
        from llmrt.models.packed_tensors import PackedWeightRegistry
        from llmrt.execution.policy import ExecutionPolicy, BackendMode

        model_dir = Path(model_path)
        safetensors = list(model_dir.glob("*.safetensors"))
        ggufs = list(model_dir.glob("*.gguf"))
        if not safetensors and ggufs:
            raise ValueError(
                f"Cannot load GGUF model '{model_dir.name}': GGUF binary format (.gguf) is not supported by the Safetensors MLX engine. Please use Safetensors or MLX-quantized format."
            )

        cfg_file = model_dir / "config.json"
        if cfg_file.exists():
            try:
                import json
                with open(cfg_file, "r", encoding="utf-8") as f:
                    c = json.load(f)
                    text_cfg = c.get("text_config", {})
                    ltypes = text_cfg.get("layer_types", c.get("layer_types", []))
                    if any("linear" in str(lt).lower() for lt in ltypes):
                        raise OperatorError(
                            f"Model '{model_dir.name}' uses hybrid Linear Attention (linear_attn / SSM) layers, which are not currently supported by the Transformer execution engine. Supported architectures: standard Transformer and MoE (Flint, DeepSeek, Mixtral, Qwen3-Coder, LLaMA, GPT-OSS)."
                        )
            except OperatorError:
                raise
            except Exception:
                pass

        manifest = SafetensorsParser.parse_directory(model_dir)

        packed_registry = PackedWeightRegistry()
        packed_registry.auto_register_qkv_layers(manifest)

        tok_file = model_dir / "tokenizer.json"
        tokenizer = HFTokenizer.from_file(tok_file) if tok_file.exists() else None

        # Resolve policy
        if policy is None:
            mode_enum = BackendMode(backend_mode) if backend_mode else BackendMode.RUNTIME_MLX
            policy = ExecutionPolicy(mode=mode_enum)

        # Resolve backend
        if policy.mode == BackendMode.RUNTIME_MLX_METAL:
            try:
                backend = MetalExecutionBackend(attention_variant="fused", prefill_variant="metal_tiled")
            except Exception:
                backend = AppleSiliconDeviceBackend()
        else:
            backend = AppleSiliconDeviceBackend()

        store = AsyncTensorStore(model_dir, manifest=manifest)
        device_mgr = DeviceMemoryManager(
            backend=backend,
            capacity_bytes=device_capacity_bytes,
        )
        memory_mgr = MemoryManager(
            store=store,
            ram_budget_bytes=ram_capacity_bytes,
            manifest=manifest,
            device_manager=device_mgr,
            packed_registry=packed_registry,
        )

        if qkv_mode is None:
            # For larger models (e.g. Llama 3B+), unfused RMSNorm + packed QKV provides exact precision
            # across deep multi-layer stacks, while smaller models (SmolLM2) use fused kernel.
            cfg_hidden = getattr(manifest.config, "hidden_size", 0) if manifest.config else 0
            qkv_mode = "packed" if cfg_hidden > 1024 else "fused"

        return cls(
            manifest=manifest,
            memory_manager=memory_mgr,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            enable_prefetch=enable_prefetch,
            prefetch_lookahead=prefetch_lookahead,
            kv_budget_bytes=kv_budget_bytes,
            block_size=block_size,
            qkv_mode=qkv_mode,
            policy=policy,
            execution_mode=execution_mode,
            quantize_weights=quantize_weights,
            quant_bits=quant_bits,
            quant_group_size=quant_group_size,
            enable_attention_sink=enable_attention_sink,
            sink_tokens=sink_tokens,
            sliding_window_size=sliding_window_size,
            quantize_kv=quantize_kv,
            kv_quant_bits=kv_quant_bits,
            kv_quant_group_size=kv_quant_group_size,
        )
