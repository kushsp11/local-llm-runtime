#!/usr/bin/env python3
"""M3A Real Model Manifest Benchmark.

Measures:
- Manifest parse time
- Number of tensors discovered
- Total model bytes
- Metadata memory footprint (via tracemalloc)
- Graph construction time
- Number of graph nodes
- Number of graph tensors
- Prefetch candidate generation time
- Largest tensor name and size
- Number of layers
- Number of shards/files
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any

from llmrt.models.adapter import LlamaArchitectureAdapter
from llmrt.models.manifest import ModelManifest
from llmrt.models.safetensors_parser import SafetensorsParser
from llmrt.execution.planner import ExecutionPlanner
from llmrt.execution.dependency_planner import TensorDependencyPlanner
from tests.fixtures import create_llama_style_fixture


def benchmark_real_model_manifest(
    model_path: Path,
    num_layers: int = 12,
    hidden_dim: int = 256,
    intermediate_dim: int = 512,
    dtype: str = "F16",
    lookahead: int = 4,
) -> dict[str, Any]:
    """Run real model manifest and execution graph benchmark."""
    # 1. Ensure model fixture exists
    if not model_path.exists():
        print(f"Creating LLaMA-style test fixture at {model_path} ({num_layers} layers)...")
        create_llama_style_fixture(
            model_path,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            dtype=dtype,
        )

    file_size = model_path.stat().st_size

    # 2. Measure manifest parse time & metadata memory footprint
    tracemalloc.start()
    t0 = time.perf_counter()
    manifest = SafetensorsParser.parse_file(model_path)
    parse_time_s = time.perf_counter() - t0
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tensor_count = manifest.tensor_count
    total_model_bytes = manifest.total_bytes
    largest_tensor = max(manifest.tensors, key=lambda t: t.nbytes)
    detected_layers = sorted({t.layer for t in manifest.tensors if t.layer is not None})
    num_layers_found = len(detected_layers)
    source_files_count = len(manifest.source_files) if manifest.source_files else 1

    # 3. Measure graph construction time
    adapter = LlamaArchitectureAdapter()
    t1 = time.perf_counter()
    graph = adapter.build_execution_graph(manifest)
    graph_time_s = time.perf_counter() - t1

    node_count = len(graph.nodes)
    graph_tensors_count = len(graph.tensors)
    graph_required_tensors = len(graph.required_tensors)

    # 4. Measure execution plan & dependency planner prefetch candidate generation
    plan = ExecutionPlanner.create_plan(graph)
    tensor_sizes = {t.name: t.nbytes for t in manifest.tensors}
    dep_planner = TensorDependencyPlanner(
        plan, max_lookahead_steps=lookahead, tensor_sizes=tensor_sizes
    )

    t2 = time.perf_counter()
    # Sample candidate generation across all steps
    candidate_counts = []
    for step_obj in plan.steps:
        cands = dep_planner.get_prefetch_candidates(current_step=step_obj.node_name, lookahead=lookahead)
        candidate_counts.append(len(cands))
    prefetch_gen_time_s = time.perf_counter() - t2
    avg_gen_time_ms = (prefetch_gen_time_s / max(1, len(plan.steps))) * 1000.0

    results: dict[str, Any] = {
        "model_file": str(model_path),
        "model_size_bytes": file_size,
        "model_size_mb": file_size / (1024 * 1024),
        "total_tensor_bytes": total_model_bytes,
        "tensor_count": tensor_count,
        "layer_count": num_layers_found,
        "shards_count": source_files_count,
        "largest_tensor_name": largest_tensor.name,
        "largest_tensor_bytes": largest_tensor.nbytes,
        "largest_tensor_mb": largest_tensor.nbytes / (1024 * 1024),
        "parse_time_s": parse_time_s,
        "parse_time_ms": parse_time_s * 1000.0,
        "metadata_peak_memory_bytes": peak_mem,
        "metadata_peak_memory_kb": peak_mem / 1024.0,
        "graph_construction_time_s": graph_time_s,
        "graph_construction_time_ms": graph_time_s * 1000.0,
        "graph_nodes": node_count,
        "graph_tensors": graph_tensors_count,
        "graph_required_tensors": graph_required_tensors,
        "prefetch_candidate_gen_total_s": prefetch_gen_time_s,
        "prefetch_candidate_gen_avg_ms": avg_gen_time_ms,
        "avg_candidates_per_step": sum(candidate_counts) / max(1, len(candidate_counts)),
    }

    return results


def print_results_table(results: dict[str, Any]) -> None:
    print("\n" + "=" * 65)
    print("        M3A Real Model Manifest & Graph Benchmark Results")
    print("=" * 65)
    print(f"Model File:                      {results['model_file']}")
    print(f"Model File Size:                 {results['model_size_mb']:.2f} MB ({results['model_size_bytes']:,} bytes)")
    print(f"Total Tensor Data:               {results['total_tensor_bytes'] / (1024*1024):.2f} MB")
    print(f"Number of Tensors:               {results['tensor_count']}")
    print(f"Number of Layers:                {results['layer_count']}")
    print(f"Number of Shards/Files:          {results['shards_count']}")
    print(f"Largest Tensor:                  {results['largest_tensor_name']}")
    print(f"Largest Tensor Size:             {results['largest_tensor_mb']:.2f} MB ({results['largest_tensor_bytes']:,} bytes)")
    print("-" * 65)
    print(f"Metadata Parse Time:             {results['parse_time_ms']:.3f} ms")
    print(f"Metadata Peak Memory:            {results['metadata_peak_memory_kb']:.2f} KB")
    print(f"Graph Construction Time:         {results['graph_construction_time_ms']:.3f} ms")
    print(f"Execution Graph Nodes:           {results['graph_nodes']}")
    print(f"Graph Required Tensors (Inputs): {results['graph_required_tensors']}")
    print(f"Total Graph Tensors (with Act):  {results['graph_tensors']}")
    print(f"Prefetch Gen Time (Avg/Step):    {results['prefetch_candidate_gen_avg_ms']:.3f} ms")
    print(f"Avg Candidates / Step:           {results['avg_candidates_per_step']:.1f}")
    print("=" * 65 + "\n")


def run_benchmark(args: argparse.Namespace) -> None:
    results = benchmark_real_model_manifest(
        model_path=args.file,
        num_layers=args.layers,
        hidden_dim=args.hidden_dim,
        intermediate_dim=args.intermediate_dim,
        lookahead=args.lookahead,
    )
    print_results_table(results)
    if getattr(args, "json", False):
        print(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="M3A Real Model Manifest Benchmark")
    parser.add_argument("--file", type=Path, default=Path("benchmarks/data/m3a_llama.safetensors"))
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--intermediate-dim", type=int, default=512)
    parser.add_argument("--lookahead", type=int, default=4)
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args()

    run_benchmark(args)


if __name__ == "__main__":
    main()
