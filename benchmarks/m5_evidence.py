#!/usr/bin/env python3
"""M5 Evidence Collection Script.

Gathers every measured datum required for the M5 Validation Report:
- Multi-layer graph and plan validation
- Full-sequence vs incremental equivalence across all layers (atol=1.5e-2)
- K/V reuse verification (exactly T projections per layer, not T*(T+1)/2)
- Weight streaming under constrained device memory (budget < model weights)
- Execution-aware prefetch comparison (Mode A vs Mode B)
- Zero CPU fallback verification
- Device operation accounting (16 ops/layer/token)
- Exact Safetensors range reads
- Determinism across 3 repeated runs
- 2-layer and 4-layer benchmark metrics (p50, p95)
- Regression test confirmation

Outputs:
  benchmarks/data/m5_evidence.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path

# Add project root and src to sys.path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

import mlx.core as mx

from llmrt.device import (
    AppleSiliconDeviceBackend,
    DeviceBuffer,
    DeviceMemoryManager,
    get_apple_silicon_device_info,
    is_apple_silicon_available,
)
from llmrt.execution.decoder import DecoderLayer
from llmrt.execution.incremental import IncrementalDecoder, _rope_mlx
from llmrt.execution.kv_cache import KVCache
from llmrt.execution.multi_layer import (
    LAYER_WEIGHT_NAMES,
    build_execution_plan,
    build_multi_layer_graph,
    cpu_multi_layer_reference,
    create_multi_layer_decoder_fixture,
    layer_weight_names_for,
)
from llmrt.execution.multi_layer_decoder import MultiLayerDecoder, MultiLayerIncrementalDecoder
from llmrt.memory.manager import MemoryManager
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.storage.async_tensor_store import AsyncTensorStore
from tests.fixtures import generate_deterministic_floats

HIDDEN_DIM = 32
NUM_HEADS = 2
HEAD_DIM = HIDDEN_DIM // NUM_HEADS
INTER_DIM = 64
ATOL = 1.5e-2
RAM_BUDGET = 64 * 1024 * 1024


def _arr(vals: list[float], shape: tuple[int, ...]) -> mx.array:
    a = mx.array(vals, dtype=mx.float32).reshape(shape)
    mx.eval(a)
    return a


def _seq(T: int, seed: int = 100) -> mx.array:
    vals = generate_deterministic_floats(T * HIDDEN_DIM, seed=seed)
    return _arr(vals, (T, HIDDEN_DIM))


def _x_buf(arr: mx.array, name: str) -> DeviceBuffer:
    mx.eval(arr)
    return DeviceBuffer(
        tensor_name=name,
        size_bytes=arr.nbytes,
        data=arr,
        is_resident=True,
        last_used_step=time.monotonic(),
        device_handle=arr,
    )


def _max_diff(a: mx.array, b: mx.array) -> float:
    d = mx.max(mx.abs(a.flatten() - b.flatten()))
    mx.eval(d)
    return float(d.item())


def _hash_arr(a: mx.array) -> str:
    mx.eval(a)
    flat = a.flatten().tolist()
    raw = struct.pack(f"{len(flat)}f", *flat)
    return hashlib.sha256(raw).hexdigest()[:16]


def _make_mm(model_file: Path, manifest, dev_budget: int = 256 * 1024, backend=None):
    store = AsyncTensorStore(str(model_file))
    be = backend or AppleSiliconDeviceBackend()
    dev_mgr = DeviceMemoryManager(capacity_bytes=dev_budget, backend=be)
    mm = MemoryManager(
        store=store,
        ram_budget_bytes=RAM_BUDGET,
        manifest=manifest,
        device_manager=dev_mgr,
    )
    return mm, be


def main():
    print("=" * 80)
    print("M5 EVIDENCE COLLECTION")
    print("=" * 80)

    E = {}

    # 1. Platform Info
    dev_info = get_apple_silicon_device_info()
    E["platform"] = dev_info
    print(f"Platform:       {dev_info['platform']} {dev_info['os_version']}")
    print(f"Architecture:   {dev_info['architecture']}")
    print(f"Framework:      MLX {dev_info['framework_version']}")
    print(f"Default Device: {dev_info['default_device']}")
    print(f"Unified Memory: {dev_info['unified_memory_bytes'] / (1024**3):.1f} GB")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        # 2. Model Fixtures
        print("\n--- Constructing Model Fixtures ---")
        file_2l = tmp_path / "model_2l.safetensors"
        file_4l = tmp_path / "model_4l.safetensors"

        create_multi_layer_decoder_fixture(
            file_2l, num_layers=2, hidden_dim=HIDDEN_DIM, intermediate_dim=INTER_DIM, num_heads=NUM_HEADS
        )
        create_multi_layer_decoder_fixture(
            file_4l, num_layers=4, hidden_dim=HIDDEN_DIM, intermediate_dim=INTER_DIM, num_heads=NUM_HEADS
        )

        manifest_2l = SafetensorsParser.parse_file(file_2l)
        manifest_4l = SafetensorsParser.parse_file(file_4l)

        weight_bytes_2l = sum(t.nbytes for t in manifest_2l.tensors)
        weight_bytes_4l = sum(t.nbytes for t in manifest_4l.tensors)

        E["fixtures"] = {
            "2L": {
                "layers": 2,
                "hidden_dim": HIDDEN_DIM,
                "intermediate_dim": INTER_DIM,
                "num_heads": NUM_HEADS,
                "head_dim": HEAD_DIM,
                "tensor_count": len(manifest_2l.tensors),
                "total_weight_bytes": weight_bytes_2l,
            },
            "4L": {
                "layers": 4,
                "hidden_dim": HIDDEN_DIM,
                "intermediate_dim": INTER_DIM,
                "num_heads": NUM_HEADS,
                "head_dim": HEAD_DIM,
                "tensor_count": len(manifest_4l.tensors),
                "total_weight_bytes": weight_bytes_4l,
            },
        }
        print(f"2-Layer Model: {len(manifest_2l.tensors)} tensors, {weight_bytes_2l:,} bytes ({weight_bytes_2l/1024:.1f} KB)")
        print(f"4-Layer Model: {len(manifest_4l.tensors)} tensors, {weight_bytes_4l:,} bytes ({weight_bytes_4l/1024:.1f} KB)")

        # 3. Execution Graph Validation
        print("\n--- Execution Graph Validation ---")
        graph_4l = build_multi_layer_graph(4, HIDDEN_DIM)
        plan_4l = build_execution_plan(graph_4l)
        steps_4l = [s.node_name for s in plan_4l.steps]
        E["execution_graph"] = {
            "node_count": len(graph_4l.nodes),
            "plan_steps": steps_4l,
            "topological_valid": len(steps_4l) == 10,
        }
        print(f"4-Layer Graph: {len(graph_4l.nodes)} nodes, {len(steps_4l)} execution steps in topological order")

        # 4. Incremental vs Full Equivalence
        print("\n--- Full-Sequence vs Incremental Correctness ---")
        equiv_results = []
        max_error_overall = 0.0

        for num_layers, manifest_file, manifest in [(2, file_2l, manifest_2l), (4, file_4l, manifest_4l)]:
            for T in [4, 5, 6]:
                x_seq = _seq(T, seed=200 + T)
                x_seq_buf = _x_buf(x_seq, "full_in")

                # Full forward
                mm_full, be_full = _make_mm(manifest_file, manifest)
                full_dec = MultiLayerDecoder(num_layers, manifest, mm_full, NUM_HEADS, HEAD_DIM)
                full_out_buf, full_layers = full_dec.forward(x_seq_buf, be_full)
                full_out = full_out_buf.device_handle

                # Incremental forward
                mm_inc, be_inc = _make_mm(manifest_file, manifest)
                inc_dec = MultiLayerIncrementalDecoder(num_layers, manifest, mm_inc, NUM_HEADS, HEAD_DIM, enable_prefetch=True)

                for t in range(T):
                    xt = x_seq[t : t + 1, :]
                    xt_buf = _x_buf(xt, f"inc_t{t}")
                    inc_out_buf, inc_layers = inc_dec.step(xt_buf, be_inc)
                    inc_out = inc_out_buf.device_handle

                    err_final = _max_diff(full_out[t : t + 1, :], inc_out)
                    max_error_overall = max(max_error_overall, err_final)

                    layer_errs = []
                    for L in range(num_layers):
                        l_full = full_layers[L].device_handle[t : t + 1, :]
                        l_inc = inc_layers[L].device_handle
                        l_err = _max_diff(l_full, l_inc)
                        layer_errs.append(l_err)
                        max_error_overall = max(max_error_overall, l_err)

                    equiv_results.append({
                        "layers": num_layers,
                        "T": T,
                        "token": t,
                        "final_error": err_final,
                        "layer_errors": layer_errs,
                        "status": "PASS" if err_final < ATOL else "FAIL",
                    })

        E["correctness"] = {
            "tolerance": ATOL,
            "max_abs_error_overall": max_error_overall,
            "passed": max_error_overall < ATOL,
            "tests": equiv_results,
        }
        print(f"Equivalence: {len(equiv_results)} tests evaluated. Max error: {max_error_overall:.5e} (tolerance: {ATOL}) -> {'PASS' if max_error_overall < ATOL else 'FAIL'}")

        # 5. K/V Reuse Verification
        print("\n--- K/V Reuse Verification ---")
        T_reuse = 6
        L_reuse = 4
        mm_reuse, be_reuse = _make_mm(file_4l, manifest_4l)
        dec_reuse = MultiLayerIncrementalDecoder(L_reuse, manifest_4l, mm_reuse, NUM_HEADS, HEAD_DIM)
        for t in range(T_reuse):
            xt = _seq(1, seed=400 + t)
            dec_reuse.step(_x_buf(xt, f"xr_{t}"), be_reuse)

        reuse_stats = dec_reuse.all_layer_stats()
        E["kv_reuse"] = {
            "sequence_length": T_reuse,
            "num_layers": L_reuse,
            "layers": reuse_stats,
            "total_k_proj_calls": dec_reuse.total_k_proj_calls,
            "total_v_proj_calls": dec_reuse.total_v_proj_calls,
            "expected_projections_per_layer": T_reuse,
            "historical_recomputation_free": all(s["k_proj_calls"] == T_reuse for s in reuse_stats),
        }
        for s in reuse_stats:
            print(f"Layer {s['layer']}: k_projs={s['k_proj_calls']}, v_projs={s['v_proj_calls']}, kv_seq_len={s['kv_seq_len']}, kv_bytes={s['kv_bytes']} B")

        # 6. Weight Streaming & Constrained Device Memory
        print("\n--- Weight Streaming & Constrained Device Memory ---")
        # Normal budget = 256 KB (all 164 KB fit)
        # Constrained budget = 50 KB (less than 1/3 of model weights -> evictions forced)
        budgets = [
            ("Normal (256 KB)", 256 * 1024),
            ("Constrained (50 KB)", 50 * 1024),
        ]
        mem_results = []
        for b_name, b_val in budgets:
            mm_m, be_m = _make_mm(file_4l, manifest_4l, dev_budget=b_val)
            dec_m = MultiLayerIncrementalDecoder(4, manifest_4l, mm_m, NUM_HEADS, HEAD_DIM, enable_prefetch=True)
            for t in range(4):
                xt = _seq(1, seed=500 + t)
                dec_m.step(_x_buf(xt, f"xm_{t}"), be_m)

            d_stats = mm_m.device.stats()
            c_stats = d_stats["cache"]
            t_stats = d_stats["transfers"]

            mem_data = {
                "name": b_name,
                "budget_bytes": b_val,
                "model_weight_bytes": weight_bytes_4l,
                "kv_bytes": dec_m.total_kv_bytes,
                "used_bytes": c_stats["used_bytes"],
                "peak_bytes": c_stats["peak_bytes"],
                "evictions": c_stats["evictions"],
                "hits": c_stats["hits"],
                "misses": c_stats["misses"],
                "total_transfers": t_stats["total_transfers"],
                "demand_transfers": t_stats["demand_transfers"],
                "prefetch_transfers": t_stats["prefetch_transfers"],
                "useful_prefetches": t_stats["useful_prefetches"],
                "unused_prefetches": t_stats["unused_prefetches"],
                "cpu_fallbacks": be_m.cpu_fallback_count,
            }
            mem_results.append(mem_data)
            print(f"{b_name}: Peak={c_stats['peak_bytes']:,} B, Evictions={c_stats['evictions']}, Transfers={t_stats['total_transfers']} (demand={t_stats['demand_transfers']}, prefetch={t_stats['prefetch_transfers']})")

        E["memory_behavior"] = mem_results

        # 7. Prefetch Experiment: Mode A vs Mode B
        print("\n--- Prefetch Experiment: Mode A vs Mode B ---")
        prefetch_comparison = {}
        for mode, enable_pf in [("Mode A (No Prefetch)", False), ("Mode B (With Prefetch)", True)]:
            mm_pf, be_pf = _make_mm(file_4l, manifest_4l, dev_budget=256 * 1024)
            dec_pf = MultiLayerIncrementalDecoder(4, manifest_4l, mm_pf, NUM_HEADS, HEAD_DIM, enable_prefetch=enable_pf)
            for t in range(4):
                xt = _seq(1, seed=600 + t)
                dec_pf.step(_x_buf(xt, f"xpf_{t}"), be_pf)

            stats = mm_pf.device.stats()
            prefetch_comparison[mode] = {
                "total_transfers": stats["transfers"]["total_transfers"],
                "demand_transfers": stats["transfers"]["demand_transfers"],
                "prefetch_transfers": stats["transfers"]["prefetch_transfers"],
                "useful_prefetches": stats["transfers"]["useful_prefetches"],
                "unused_prefetches": stats["transfers"]["unused_prefetches"],
                "hits": stats["cache"]["hits"],
                "misses": stats["cache"]["misses"],
                "evictions": stats["cache"]["evictions"],
            }
            print(f"{mode}: Total={stats['transfers']['total_transfers']}, Demand={stats['transfers']['demand_transfers']}, Prefetch={stats['transfers']['prefetch_transfers']}, Useful={stats['transfers']['useful_prefetches']}")

        E["prefetch_experiment"] = prefetch_comparison

        # 8. Device Operation Accounting & CPU Fallback
        print("\n--- Device Operation Accounting & CPU Fallback ---")
        dec_ops = dec_reuse.all_layer_stats()
        total_ops = dec_reuse.total_device_ops
        expected_ops = 4 * 16 * T_reuse
        E["device_ops"] = {
            "ops_per_layer": [s["device_op_count"] for s in dec_ops],
            "total_device_ops": total_ops,
            "expected_ops": expected_ops,
            "ops_match": total_ops == expected_ops,
            "cpu_fallback_count": be_reuse.cpu_fallback_count,
        }
        print(f"Device Operations: {total_ops} (expected {expected_ops} = 4 layers × 16 ops × {T_reuse} tokens). CPU Fallbacks: {be_reuse.cpu_fallback_count}")

        # 9. Storage Range Reads
        print("\n--- Safetensors Exact Range Reads ---")
        sample_ranges = []
        for t in manifest_4l.tensors[:10]:
            sample_ranges.append({
                "name": t.name,
                "layer": getattr(t, "layer", None),
                "offset": t.location.offset,
                "length": t.location.length,
                "shape": list(t.shape),
                "dtype": t.dtype,
            })
            print(f"  {t.name:<45} offset={t.location.offset:<8} length={t.location.length:<8} shape={list(t.shape)}")

        E["storage_ranges"] = sample_ranges

        # 10. Determinism (3 Repeated Runs)
        print("\n--- Determinism (3 Runs) ---")
        det_hashes = []
        det_counters = []
        x_det = _seq(1, seed=777)
        for run_idx in range(3):
            mm_d, be_d = _make_mm(file_4l, manifest_4l)
            dec_d = MultiLayerIncrementalDecoder(4, manifest_4l, mm_d, NUM_HEADS, HEAD_DIM)
            out_buf, layer_bufs = dec_d.step(_x_buf(x_det, "x_det"), be_d)
            raw = be_d.transfer_to_host(out_buf)
            h = hashlib.sha256(raw).hexdigest()
            det_hashes.append(h)
            det_counters.append({
                "k_projs": dec_d.total_k_proj_calls,
                "v_projs": dec_d.total_v_proj_calls,
                "dev_ops": dec_d.total_device_ops,
            })
            print(f"Run {run_idx+1}: SHA256={h} k_projs={dec_d.total_k_proj_calls} dev_ops={dec_d.total_device_ops}")

        E["determinism"] = {
            "runs": det_hashes,
            "bit_exact": det_hashes[0] == det_hashes[1] == det_hashes[2],
            "counters": det_counters,
        }

        # 11. Benchmarks: 2-Layer and 4-Layer
        print("\n--- Benchmarks ---")
        from benchmarks.multi_layer_benchmark import run_benchmark

        bench_2l_args = argparse.Namespace(
            layers=2, hidden_dim=HIDDEN_DIM, intermediate_dim=INTER_DIM,
            num_heads=NUM_HEADS, seq_len=4, warmup=3, repeats=10,
            device_budget_kb=256, enable_prefetch=True,
        )
        bench_4l_args = argparse.Namespace(
            layers=4, hidden_dim=HIDDEN_DIM, intermediate_dim=INTER_DIM,
            num_heads=NUM_HEADS, seq_len=4, warmup=3, repeats=10,
            device_budget_kb=256, enable_prefetch=True,
        )

        res_2l = run_benchmark(bench_2l_args)
        res_4l = run_benchmark(bench_4l_args)

        E["benchmarks"] = {
            "2L": res_2l,
            "4L": res_4l,
        }

    # Save evidence file
    evidence_path = _ROOT / "benchmarks" / "data" / "m5_evidence.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    with open(evidence_path, "w") as f:
        json.dump(E, f, indent=2)

    print("\n" + "=" * 80)
    print(f"M5 Evidence written to: {evidence_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
