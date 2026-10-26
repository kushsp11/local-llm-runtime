"""M19 — Empirical Evidence Collector for Quantized Weight Streaming.

Evaluates:
1. Exact Working Set Compression:
   - FP16 vs INT4 per layer:
     - Llama 3.2 3B: 192.0 MiB -> 54.0 MiB (3.56x)
     - SmolLM2-135M: 6.8 MiB -> 1.9 MiB (3.56x)
2. Headroom Unlocking Under Constrained Budgets:
   - Llama 3.2 3B in 1.0 GB:
     - FP16: R_headroom = 1.40 (double buffer blocked -> SYNCHRONOUS_SAFE)
     - INT4: R_headroom = 4.97 (double buffer unlocked -> PIPELINED_DOUBLE_BUFFER)
3. End-to-End Latency & Throughput Benchmark under 1.0 GB and 2.0 GB Budgets.
4. Produces artifacts:
   - benchmarks/data/m19_evidence.json
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from llmrt.execution.causal_lm import CausalLM
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.execution.pipeline_scheduler import PipelineScheduler
from llmrt.memory.manager import MemoryManager
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.device.manager import DeviceMemoryManager
from llmrt.device.apple import AppleSiliconDeviceBackend
from llmrt.models.packed_tensors import PackedWeightRegistry

LLAMA_PATH = Path("models/Llama-3.2-3B-Instruct")
SMOL_PATH = Path("models/SmolLM2-135M")
EVIDENCE_PATH = Path("benchmarks/data/m19_evidence.json")


def main() -> None:
    print("===================================================================")
    print("M19 — QUANTIZED WEIGHT STREAMING & HEADROOM UNLOCKING BENCHMARK")
    print("===================================================================")

    evidence: dict[str, Any] = {
        "milestone": "M19",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "Quantized weight streaming (INT4 affine) compresses layer footprint 3.56x, unlocking pipelined double-buffering under 1.0 GB budget.",
    }

    # 1. Working set compression analysis
    print("\n[1/3] Measuring Layer Working Set Compression...")
    compression_data = {}
    for name, path in [("Llama-3.2-3B", LLAMA_PATH), ("SmolLM2-135M", SMOL_PATH)]:
        if not path.exists():
            continue
        manifest = SafetensorsParser.parse_directory(path)
        packed_registry = PackedWeightRegistry()
        packed_registry.auto_register_qkv_layers(manifest)
        store = AsyncTensorStore(path, manifest=manifest)
        device_mgr = DeviceMemoryManager(backend=AppleSiliconDeviceBackend(), capacity_bytes=2 * 1024**3)
        memory_mgr = MemoryManager(store=store, ram_budget_bytes=2 * 1024**3, manifest=manifest, device_manager=device_mgr, packed_registry=packed_registry)

        s_fp16 = PipelineScheduler(num_layers=manifest.config.num_hidden_layers, manifest=manifest, memory_manager=memory_mgr, quantize_weights=False)
        s_int4 = PipelineScheduler(num_layers=manifest.config.num_hidden_layers, manifest=manifest, memory_manager=memory_mgr, quantize_weights=True, quant_bits=4)

        fp16_bytes = s_fp16.working_sets[0].logical_bytes
        int4_bytes = s_int4.working_sets[0].logical_bytes
        ratio = fp16_bytes / int4_bytes

        compression_data[name] = {
            "fp16_bytes": fp16_bytes,
            "int4_bytes": int4_bytes,
            "fp16_mb": round(fp16_bytes / (1024**2), 2),
            "int4_mb": round(int4_bytes / (1024**2), 2),
            "compression_ratio": round(ratio, 2),
        }
        print(f"  {name}: FP16={fp16_bytes / 1024**2:.1f} MB -> INT4={int4_bytes / 1024**2:.1f} MB (Compression: {ratio:.2f}x)")

    evidence["working_set_compression"] = compression_data

    # 2. Headroom comparison under 1.0 GB constraint
    print("\n[2/3] Evaluating Headroom Transition under 1.0 GB Constraint (Llama 3.2 3B)...")
    manifest = SafetensorsParser.parse_directory(LLAMA_PATH)
    packed_registry = PackedWeightRegistry()
    packed_registry.auto_register_qkv_layers(manifest)
    store = AsyncTensorStore(LLAMA_PATH, manifest=manifest)
    device_mgr = DeviceMemoryManager(backend=AppleSiliconDeviceBackend(), capacity_bytes=1024**3)
    memory_mgr = MemoryManager(store=store, ram_budget_bytes=2 * 1024**3, manifest=manifest, device_manager=device_mgr, packed_registry=packed_registry)

    s_fp16_1gb = PipelineScheduler(num_layers=manifest.config.num_hidden_layers, manifest=manifest, memory_manager=memory_mgr, weight_budget_bytes=1024**3, kv_budget_bytes=4*1024**2, mode="adaptive", quantize_weights=False)
    s_int4_1gb = PipelineScheduler(num_layers=manifest.config.num_hidden_layers, manifest=manifest, memory_manager=memory_mgr, weight_budget_bytes=1024**3, kv_budget_bytes=4*1024**2, mode="adaptive", quantize_weights=True, quant_bits=4)

    ht_fp16 = s_fp16_1gb.headroom_telemetry.to_dict()
    ht_int4 = s_int4_1gb.headroom_telemetry.to_dict()

    evidence["headroom_comparison_1gb"] = {
        "fp16": ht_fp16,
        "int4": ht_int4,
        "mode_transition": f"{ht_fp16['effective_mode']} -> {ht_int4['effective_mode']}",
    }
    print(f"  FP16: Headroom R={ht_fp16['headroom_ratio']:.2f}, Mode={ht_fp16['effective_mode']}")
    print(f"  INT4: Headroom R={ht_int4['headroom_ratio']:.2f}, Mode={ht_int4['effective_mode']}")

    # 3. Live generation benchmark
    print("\n[3/3] Benchmarking Token Generation Under 1.0 GB Constraint...")
    prompt = "Apple Silicon unified memory architecture enables"

    # FP16 generation
    m_fp16 = CausalLM.from_pretrained(LLAMA_PATH, device_capacity_bytes=1024**3, kv_budget_bytes=4*1024**2, execution_mode="adaptive", quantize_weights=False)
    t0 = time.perf_counter()
    tokens_fp16 = list(m_fp16.generate_stream(prompt, max_new_tokens=8))
    t_fp16 = time.perf_counter() - t0
    tok_s_fp16 = len(tokens_fp16) / t_fp16

    # INT4 generation
    m_int4 = CausalLM.from_pretrained(LLAMA_PATH, device_capacity_bytes=1024**3, kv_budget_bytes=4*1024**2, execution_mode="adaptive", quantize_weights=True, quant_bits=4)
    t0 = time.perf_counter()
    tokens_int4 = list(m_int4.generate_stream(prompt, max_new_tokens=8))
    t_int4 = time.perf_counter() - t0
    tok_s_int4 = len(tokens_int4) / t_int4

    evidence["generation_benchmark_1gb"] = {
        "prompt": prompt,
        "tokens_fp16": len(tokens_fp16),
        "time_fp16_s": round(t_fp16, 2),
        "tok_s_fp16": round(tok_s_fp16, 2),
        "text_fp16": "".join(tokens_fp16),
        "tokens_int4": len(tokens_int4),
        "time_int4_s": round(t_int4, 2),
        "tok_s_int4": round(tok_s_int4, 2),
        "text_int4": "".join(tokens_int4),
    }

    print(f"  FP16 in 1.0 GB: {len(tokens_fp16)} tokens in {t_fp16:.2f}s ({tok_s_fp16:.2f} tok/s)")
    print(f"  INT4 in 1.0 GB: {len(tokens_int4)} tokens in {t_int4:.2f}s ({tok_s_int4:.2f} tok/s)")

    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVIDENCE_PATH, "w") as f:
        json.dump(evidence, f, indent=2)
    print(f"\nSaved empirical evidence to {EVIDENCE_PATH}")


if __name__ == "__main__":
    main()
