import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="llmrt", description="Local LLM Runtime CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Show llmrt version")

    bench_parser = sub.add_parser("benchmark", help="Run prefetch benchmark")
    bench_sub = bench_parser.add_subparsers(dest="benchmark_type")
    
    # storage/m1 prefetch benchmark
    m1_parser = bench_sub.add_parser("storage", help="Run storage & window prefetch benchmark")
    m1_parser.add_argument("--tensor-size-mb", type=float, default=4.0)
    m1_parser.add_argument("--tensors", type=int, default=128)
    m1_parser.add_argument("--passes", type=int, default=2)
    m1_parser.add_argument("--prefetch-window", type=int, default=4)
    m1_parser.add_argument("--compute-ms", type=float, default=2.0)
    m1_parser.add_argument("--cache-size-mb", type=float, default=32.0)
    m1_parser.add_argument("--workers", type=int, default=4)
    m1_parser.add_argument("--io-delay-ms", type=float, default=0.0)
    m1_parser.add_argument("--direct-io", action="store_true")
    m1_parser.add_argument("--matrix", action="store_true")
    m1_parser.add_argument(
        "--file", type=Path, default=Path("benchmarks/data/prefetch_model.bin")
    )

    # execution prefetch benchmark (M2)
    m2_parser = bench_sub.add_parser("execution-prefetch", help="Run M2 execution-aware prefetch benchmark")
    m2_parser.add_argument("--tensor-size-mb", type=float, default=2.0)
    m2_parser.add_argument("--layers", type=int, default=2)
    m2_parser.add_argument("--cache-size-mb", type=float, default=8.0)
    m2_parser.add_argument("--compute-ms", type=float, default=2.0)
    m2_parser.add_argument("--io-delay-ms", type=float, default=1.0)
    m2_parser.add_argument("--lookahead", type=int, default=3)
    m2_parser.add_argument("--workers", type=int, default=4)
    m2_parser.add_argument("--direct-io", action="store_true")
    m2_parser.add_argument(
        "--workload",
        choices=["transformer", "non_sequential"],
        default="non_sequential",
    )
    m2_parser.add_argument(
        "--file", type=Path, default=Path("benchmarks/data/m2_model.bin")
    )

    # real model manifest benchmark (M3A)
    m3a_parser = bench_sub.add_parser("real-model-manifest", help="Run M3A real model manifest & graph benchmark")
    m3a_parser.add_argument("--layers", type=int, default=12)
    m3a_parser.add_argument("--hidden-dim", type=int, default=256)
    m3a_parser.add_argument("--intermediate-dim", type=int, default=512)
    m3a_parser.add_argument("--lookahead", type=int, default=4)
    m3a_parser.add_argument("--json", action="store_true", help="Print JSON output")
    m3a_parser.add_argument(
        "--file", type=Path, default=Path("benchmarks/data/m3a_llama.safetensors")
    )

    # device memory benchmark (M3B)
    m3b_parser = bench_sub.add_parser("device-memory", help="Run M3B Host RAM <-> Device Memory benchmark")
    m3b_parser.add_argument("--device-capacity-mb", type=float, default=8.0, help="Device memory capacity in MB")
    m3b_parser.add_argument("--tensor-size-mb", type=float, default=2.0, help="Tensor size in MB")
    m3b_parser.add_argument("--transfer-latency-ms", type=float, default=2.0, help="Simulated transfer latency in ms")
    m3b_parser.add_argument("--compute-latency-ms", type=float, default=2.0, help="Simulated compute latency in ms")
    m3b_parser.add_argument("--layers", type=int, default=2, help="Number of layers if transformer workload")
    m3b_parser.add_argument("--lookahead", type=int, default=3, help="Prefetch lookahead window")
    m3b_parser.add_argument("--workers", type=int, default=4, help="Concurrent transfer worker threads")
    m3b_parser.add_argument("--workload", choices=["non_sequential", "transformer"], default="non_sequential")
    m3b_parser.add_argument("--no-sweep", action="store_true", help="Skip compute/transfer latency sweep")
    m3b_parser.add_argument("--json", action="store_true", help="Print JSON output")
    m3b_parser.add_argument(
        "--file", type=Path, default=Path("benchmarks/data/m3b_device_model.bin")
    )

    # apple device benchmark (M3C)
    m3c_parser = bench_sub.add_parser("apple-device", help="Run M3C Apple Silicon real device benchmark")
    m3c_parser.add_argument("--warmup", type=int, default=3, help="Number of warmup iterations (>= 3)")
    m3c_parser.add_argument("--repeats", type=int, default=10, help="Number of repetitions per measurement (>= 10)")

    # transformer layer benchmark (M4A)
    m4a_parser = bench_sub.add_parser("transformer-layer", help="Run M4A real transformer decoder layer benchmark")
    m4a_parser.add_argument("--hidden-dim", type=int, default=64, help="Model hidden dimension")
    m4a_parser.add_argument("--intermediate-dim", type=int, default=128, help="MLP intermediate dimension")
    m4a_parser.add_argument("--seq-len", type=int, default=4, help="Sequence length tokens")
    m4a_parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    m4a_parser.add_argument("--repeats", type=int, default=10, help="Measured repetitions")
    m4a_parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")

    # multi layer benchmark (M5)
    m5_parser = bench_sub.add_parser("multi-layer", help="Run M5 multi-layer incremental decoder benchmark")
    m5_parser.add_argument("--layers", type=int, default=2, help="Number of decoder layers (2 or 4)")
    m5_parser.add_argument("--hidden-dim", type=int, default=32, help="Model hidden dimension")
    m5_parser.add_argument("--intermediate-dim", type=int, default=64, help="MLP intermediate dimension")
    m5_parser.add_argument("--num-heads", type=int, default=2, help="Number of attention heads")
    m5_parser.add_argument("--seq-len", type=int, default=4, help="Sequence length tokens")
    m5_parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    m5_parser.add_argument("--repeats", type=int, default=10, help="Measured repetitions")
    m5_parser.add_argument("--device-budget-kb", type=int, default=256, help="Device memory budget in KB")
    m5_parser.add_argument("--enable-prefetch", action="store_true", default=True, help="Enable prefetch")
    m5_parser.add_argument("--no-prefetch", dest="enable_prefetch", action="store_false", help="Disable prefetch")

    # generation benchmark (M6)
    m6_parser = bench_sub.add_parser("generate", help="Run M6 end-to-end autoregressive generation benchmark")
    m6_parser.add_argument("--prompt", type=str, default="hello world test pass", help="Prompt text")
    m6_parser.add_argument("--max-new-tokens", type=int, default=8, help="Number of new tokens to generate")
    m6_parser.add_argument("--layers", type=int, default=2, help="Number of decoder layers (2 or 4)")
    m6_parser.add_argument("--hidden-dim", type=int, default=32, help="Model hidden dimension")
    m6_parser.add_argument("--intermediate-dim", type=int, default=64, help="MLP intermediate dimension")
    m6_parser.add_argument("--num-heads", type=int, default=2, help="Number of attention heads")
    m6_parser.add_argument("--vocab-size", type=int, default=32, help="Vocab size")
    m6_parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    m6_parser.add_argument("--repeats", type=int, default=10, help="Measured repetitions")
    # real model benchmark (M7)
    m7_parser = bench_sub.add_parser("real-model", help="Run M7 real pretrained model benchmark")
    m7_parser.add_argument("--model-path", type=str, default="models/SmolLM2-135M", help="Path to pretrained model directory")
    m7_parser.add_argument("--prompt", type=str, default="Hello world", help="Prompt text")
    m7_parser.add_argument("--max-new-tokens", type=int, default=8, help="Number of new tokens to generate")
    m7_parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    m7_parser.add_argument("--repeats", type=int, default=10, help="Measured repetitions")
    m7_parser.add_argument("--device-budget-mb", type=int, default=512, help="Device memory budget in MB")
    m7_parser.add_argument("--enable-prefetch", action="store_true", default=True, help="Enable prefetch")
    m7_parser.add_argument("--no-prefetch", dest="enable_prefetch", action="store_false", help="Disable prefetch")

    # long context & KV memory management benchmark (M8)
    m8_parser = bench_sub.add_parser("long-context", help="Run M8 long-context & KV memory management benchmark")
    m8_parser.add_argument("--model-path", type=str, default="models/SmolLM2-135M", help="Path to pretrained model directory")
    m8_parser.add_argument("--context-length", type=int, default=1024, help="Target total sequence/context length")
    m8_parser.add_argument("--max-new-tokens", type=int, default=8, help="Number of new tokens to generate")
    m8_parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations")
    m8_parser.add_argument("--repeats", type=int, default=5, help="Measured repetitions")
    m8_parser.add_argument("--device-budget-mb", type=int, default=512, help="Device memory budget in MB")
    m8_parser.add_argument("--kv-budget-mb", type=int, default=None, help="KV device budget in MB")
    m8_parser.add_argument("--enable-prefetch", action="store_true", default=True, help="Enable prefetch")
    m8_parser.add_argument("--no-prefetch", dest="enable_prefetch", action="store_false", help="Disable prefetch")

    inspect_parser = sub.add_parser("inspect", help="Inspect model manifest or file")
    inspect_parser.add_argument("manifest_path", type=Path, help="Path to manifest JSON or model binary")

    devinfo_parser = sub.add_parser("device-info", help="Show Apple Silicon hardware & device backend info")

    # Interactive and batch generation CLI
    gen_cmd = sub.add_parser("generate", help="Generate text from model under explicit memory budget")
    gen_cmd.add_argument("--model", type=str, default="models/Llama-3.2-3B-Instruct", help="Model path")
    gen_cmd.add_argument("--prompt", type=str, required=True, help="Input prompt text")
    gen_cmd.add_argument("--budget-gb", type=float, default=2.0, help="Device memory budget in GB")
    gen_cmd.add_argument("--kv-budget-mb", type=float, default=4.0, help="KV cache budget in MB")
    gen_cmd.add_argument("--max-tokens", type=int, default=32, help="Max tokens to generate")
    gen_cmd.add_argument("--mode", choices=["adaptive", "pipelined", "segmented"], default="adaptive", help="Execution mode")
    gen_cmd.add_argument("--quantize", action="store_true", help="Enable group-wise INT4 weight quantization")
    gen_cmd.add_argument("--quant-bits", type=int, choices=[4, 8], default=4, help="Quantization bit precision")
    gen_cmd.add_argument("--quantize-kv", action="store_true", help="Enable group-wise KV cache quantization (INT8/INT4)")
    gen_cmd.add_argument("--kv-bits", type=int, choices=[4, 8], default=8, help="KV cache quantization bit precision")
    gen_cmd.add_argument("--speculative", action="store_true", help="Enable speculative decoding acceleration")
    gen_cmd.add_argument("--speculative-k", type=int, default=4, help="Number of speculative candidate tokens")
    gen_cmd.add_argument("--infinite-stream", action="store_true", help="Enable StreamingLLM attention sinks for infinite token generation")
    gen_cmd.add_argument("--sink-tokens", type=int, default=4, help="Number of initial attention sink tokens to permanently preserve")
    gen_cmd.add_argument("--window-size", type=int, default=None, help="Sliding window size in tokens")
    gen_cmd.add_argument("--chat-format", action="store_true", help="Wrap prompt with instruct chat template (e.g. ChatML for Qwen, Llama-3)")
    gen_cmd.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty factor (default 1.1)")

    chat_cmd = sub.add_parser("chat", help="Interactive terminal chat under explicit memory budget")
    chat_cmd.add_argument("--model", type=str, default="models/Llama-3.2-3B-Instruct", help="Model path")
    chat_cmd.add_argument("--budget-gb", type=float, default=2.0, help="Device memory budget in GB")
    chat_cmd.add_argument("--kv-budget-mb", type=float, default=4.0, help="KV cache budget in MB")
    chat_cmd.add_argument("--max-tokens", type=int, default=64, help="Max tokens per response")
    chat_cmd.add_argument("--mode", choices=["adaptive", "pipelined", "segmented"], default="adaptive", help="Execution mode")
    chat_cmd.add_argument("--quantize", action="store_true", help="Enable group-wise INT4 weight quantization")
    chat_cmd.add_argument("--quant-bits", type=int, choices=[4, 8], default=4, help="Quantization bit precision")
    chat_cmd.add_argument("--quantize-kv", action="store_true", help="Enable group-wise KV cache quantization (INT8/INT4)")
    chat_cmd.add_argument("--kv-bits", type=int, choices=[4, 8], default=8, help="KV cache quantization bit precision")
    chat_cmd.add_argument("--speculative", action="store_true", help="Enable speculative decoding acceleration")
    chat_cmd.add_argument("--speculative-k", type=int, default=4, help="Number of speculative candidate tokens")
    chat_cmd.add_argument("--infinite-stream", action="store_true", help="Enable StreamingLLM attention sinks for infinite multi-turn chat")
    chat_cmd.add_argument("--sink-tokens", type=int, default=4, help="Number of initial attention sink tokens to permanently preserve")
    chat_cmd.add_argument("--window-size", type=int, default=None, help="Sliding window size in tokens")
    chat_cmd.add_argument("--repetition-penalty", type=float, default=1.1, help="Repetition penalty factor (default 1.1)")

    serve_cmd = sub.add_parser("serve", help="Start local OpenAI & Anthropic-compatible server with Web UI")
    serve_cmd.add_argument("--model", type=str, default=None, help="Model path")
    serve_cmd.add_argument("--host", type=str, default="127.0.0.1", help="Host address to bind (default: 127.0.0.1)")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Port to bind")
    serve_cmd.add_argument("--budget-gb", type=float, default=2.0, help="Device memory budget in GB")
    serve_cmd.add_argument("--kv-budget-mb", type=float, default=4.0, help="KV cache budget in MB")
    serve_cmd.add_argument("--mode", choices=["adaptive", "pipelined", "segmented"], default="adaptive", help="Execution mode")
    serve_cmd.add_argument("--quantize", action="store_true", help="Enable group-wise INT4 weight quantization")
    serve_cmd.add_argument("--quant-bits", type=int, choices=[4, 8], default=4, help="Quantization bit precision")
    serve_cmd.add_argument("--quantize-kv", action="store_true", help="Enable group-wise KV cache quantization (INT8/INT4)")
    serve_cmd.add_argument("--kv-bits", type=int, choices=[4, 8], default=8, help="KV cache quantization bit precision")
    serve_cmd.add_argument("--speculative", action="store_true", help="Enable speculative decoding acceleration")
    serve_cmd.add_argument("--speculative-k", type=int, default=4, help="Number of speculative candidate tokens")
    serve_cmd.add_argument("--infinite-stream", action="store_true", default=True, help="Enable StreamingLLM attention sinks")
    serve_cmd.add_argument("--sink-tokens", type=int, default=4, help="Number of attention sink tokens")
    serve_cmd.add_argument("--window-size", type=int, default=2048, help="Sliding window size in tokens")
    serve_cmd.add_argument("--repetition-penalty", type=float, default=1.15, help="Repetition penalty factor")
    serve_cmd.add_argument("--api-key", type=str, default=None, help="Optional API key for Bearer auth (or set LLMRT_API_KEY)")
    serve_cmd.add_argument("--allow-unauthenticated", action="store_true", default=False, help="Explicitly permit binding to external network interfaces without an API key (insecure)")
    serve_cmd.add_argument("--open-browser", action="store_true", help="Automatically open Web UI in browser on launch")

    ui_cmd = sub.add_parser("ui", help="Launch local Web UI & API server in browser")
    ui_cmd.add_argument("--model", type=str, default=None, help="Model path")
    ui_cmd.add_argument("--host", type=str, default="127.0.0.1", help="Host address to bind")
    ui_cmd.add_argument("--port", type=int, default=8000, help="Port to bind")
    ui_cmd.add_argument("--budget-gb", type=float, default=2.0, help="Device memory budget in GB")
    ui_cmd.add_argument("--kv-budget-mb", type=float, default=4.0, help="KV cache budget in MB")
    ui_cmd.add_argument("--mode", choices=["adaptive", "pipelined", "segmented"], default="adaptive", help="Execution mode")
    ui_cmd.add_argument("--quantize", action="store_true", help="Enable group-wise INT4 weight quantization")
    ui_cmd.add_argument("--quant-bits", type=int, choices=[4, 8], default=4, help="Quantization bit precision")
    ui_cmd.add_argument("--quantize-kv", action="store_true", help="Enable group-wise KV cache quantization (INT8/INT4)")
    ui_cmd.add_argument("--kv-bits", type=int, choices=[4, 8], default=8, help="KV cache quantization bit precision")
    ui_cmd.add_argument("--speculative", action="store_true", help="Enable speculative decoding acceleration")
    ui_cmd.add_argument("--speculative-k", type=int, default=4, help="Number of speculative candidate tokens")
    ui_cmd.add_argument("--infinite-stream", action="store_true", default=True, help="Enable StreamingLLM attention sinks")
    ui_cmd.add_argument("--sink-tokens", type=int, default=4, help="Number of attention sink tokens")
    ui_cmd.add_argument("--window-size", type=int, default=2048, help="Sliding window size in tokens")
    ui_cmd.add_argument("--autoload", action="store_true", default=False, help="Auto-load model immediately on launch instead of waiting for UI Load button")
    ui_cmd.add_argument("--no-open", dest="open_browser", action="store_false", default=True, help="Do not open browser automatically")
    ui_cmd.add_argument("--repetition-penalty", type=float, default=1.15, help="Repetition penalty factor")
    ui_cmd.add_argument("--api-key", type=str, default=None, help="Optional API key for Bearer auth")
    ui_cmd.add_argument("--allow-unauthenticated", action="store_true", default=False, help="Explicitly permit binding to external network interfaces without an API key (insecure)")

    pull_cmd = sub.add_parser("pull", help="Download compatible model from Hugging Face Hub")
    pull_cmd.add_argument("repo_id", type=str, help="Hugging Face repo ID (e.g. mlx-community/Llama-3.2-3B-Instruct-4bit)")
    pull_cmd.add_argument("--dest", type=Path, default=None, help="Custom destination directory")

    launch_cmd = sub.add_parser("launch", help="Launch Claude Code or Codex connected to local llmrt server")
    launch_cmd.add_argument("client", choices=["claude", "codex", "codex_app"], help="Client to launch")
    launch_cmd.add_argument("--host", type=str, default="127.0.0.1", help="llmrt server host (default: 127.0.0.1)")
    launch_cmd.add_argument("--port", type=int, default=8000, help="llmrt server port (default: 8000)")
    launch_cmd.add_argument("--model", type=str, default=None, help="Optional model name to pass to client")
    launch_cmd.add_argument("--api-key", type=str, default=None, help="Optional API key (or set LLMRT_API_KEY)")
    launch_cmd.add_argument("extra_args", nargs=argparse.REMAINDER, help="Extra arguments forwarded to the client")

    args = parser.parse_args()

    if args.command == "version":
        from llmrt import __version__
        print(f"llmrt version {__version__}")
    elif args.command == "device-info":
        from llmrt.device import get_apple_silicon_device_info, is_apple_silicon_available
        info = get_apple_silicon_device_info()
        print("Apple Silicon Device")
        print("--------------------")
        print(f"Platform:           {info['platform']} ({info['os_version']})")
        print(f"Architecture:       {info['architecture']}")
        print(f"Backend:            {info['backend']}")
        print(f"Framework Version:  {info['framework_version']}")
        print(f"Device:             {info['default_device']}")
        if info.get("unified_memory_bytes"):
            print(f"Unified Memory:     {info['unified_memory_bytes'] / (1024**3):.1f} GB")
        else:
            print("Unified Memory:     unknown")
        print(f"Backend Status:     {'AVAILABLE' if info['available'] else 'UNAVAILABLE'}")
    elif args.command == "benchmark":
        if getattr(args, "benchmark_type", None) == "apple-device":
            from benchmarks.apple_device_benchmark import run_benchmark as run_m3c
            run_m3c(args)
        elif getattr(args, "benchmark_type", None) == "device-memory":
            from benchmarks.device_memory_benchmark import run_benchmark as run_m3b
            run_m3b(args)
        elif getattr(args, "benchmark_type", None) == "execution-prefetch":
            from benchmarks.execution_prefetch_benchmark import run_benchmark as run_m2
            run_m2(args)
        elif getattr(args, "benchmark_type", None) == "real-model-manifest":
            from benchmarks.real_model_manifest_benchmark import run_benchmark as run_m3a
            run_m3a(args)
        elif getattr(args, "benchmark_type", None) == "transformer-layer":
            from benchmarks.transformer_layer_benchmark import run_benchmark as run_m4a
            run_m4a(args)
        elif getattr(args, "benchmark_type", None) == "multi-layer":
            from benchmarks.multi_layer_benchmark import run_benchmark as run_m5
            run_m5(args)
        elif getattr(args, "benchmark_type", None) == "generate":
            from benchmarks.generation_benchmark import run_benchmark as run_m6
            run_m6(args)
        elif getattr(args, "benchmark_type", None) == "real-model":
            from benchmarks.real_model_benchmark import run_benchmark as run_m7
            run_m7(args)
        elif getattr(args, "benchmark_type", None) == "long-context":
            from benchmarks.long_context_benchmark import run_benchmark as run_m8
            run_m8(args)
        else:
            from benchmarks.prefetch_benchmark import run_benchmark as run_m1
            run_m1(args)

    elif args.command == "inspect":
        if args.manifest_path.suffix == ".json":
            from llmrt.storage.manifest import ModelManifest
            manifest = ModelManifest.load(args.manifest_path)
            print(f"Model: {manifest.name}, Source: {manifest.source}, Tensors: {len(manifest.tensors)}")
            for t in manifest.tensors[:10]:
                print(f"  {t.name}: offset={t.offset}, nbytes={t.nbytes}, dtype={t.dtype}, shape={t.shape}")
            if len(manifest.tensors) > 10:
                print(f"  ... and {len(manifest.tensors) - 10} more tensors")
        elif args.manifest_path.exists():
            size = args.manifest_path.stat().st_size
            print(f"File: {args.manifest_path}, Size: {size} bytes ({size / (1024*1024):.2f} MB)")
        else:
            print(f"File not found: {args.manifest_path}")

    elif args.command == "generate":
        import sys
        import time
        from llmrt.execution.causal_lm import CausalLM

        budget_bytes = int(args.budget_gb * 1024 * 1024 * 1024)
        kv_budget_bytes = int(args.kv_budget_mb * 1024 * 1024) if args.kv_budget_mb else None

        print(f"Loading model from {args.model}...")
        q_info = f" | Quantization: INT{args.quant_bits}" if args.quantize else ""
        print(f"Memory Budget: {args.budget_gb:.2f} GB | KV Budget: {args.kv_budget_mb:.1f} MB | Mode: {args.mode}{q_info}")

        model = CausalLM.from_pretrained(
            args.model,
            device_capacity_bytes=budget_bytes,
            kv_budget_bytes=kv_budget_bytes,
            backend_mode="runtime_mlx",
            execution_mode=args.mode,
            enable_prefetch=True,
            prefetch_lookahead=1,
            quantize_weights=args.quantize,
            quant_bits=args.quant_bits,
            quantize_kv=getattr(args, "quantize_kv", False),
            kv_quant_bits=getattr(args, "kv_bits", 8),
            enable_attention_sink=args.infinite_stream,
            sink_tokens=args.sink_tokens,
            sliding_window_size=args.window_size,
        )

        ps = model.multi_layer_decoder.pipeline_scheduler
        if ps is not None:
            ht = ps.headroom_telemetry
            print(f"Scheduling Telemetry: Mode={ht.effective_mode}, Headroom R={ht.headroom_ratio:.2f}, Layer={ht.layer_working_set_bytes / (1024*1024):.1f}MB")

        prompt = args.prompt
        model_name = str(args.model).lower()
        if getattr(args, "chat_format", False) and "<|im_start|>" not in prompt and "<|start_header_id|>" not in prompt:
            if "qwen" in model_name:
                prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            elif "llama" in model_name:
                prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            else:
                prompt = f"User: {prompt}\nAssistant:"

        print("\n--- Output ---")
        t0 = time.perf_counter()
        token_count = 0
        if args.speculative:
            gen_stream = model.generate_speculative_stream(
                prompt,
                max_new_tokens=args.max_tokens,
                draft_k=args.speculative_k,
            )
        else:
            gen_stream = model.generate_stream(
                prompt,
                max_new_tokens=args.max_tokens,
                use_batched_prefill=True,
                repetition_penalty=args.repetition_penalty,
            )

        for chunk in gen_stream:
            if any(eos_tag in chunk for eos_tag in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>")):
                break
            sys.stdout.write(chunk)
            sys.stdout.flush()
            token_count += 1
        elapsed = time.perf_counter() - t0
        print("\n--------------")
        tok_rate = token_count / elapsed if elapsed > 0 else 0
        print(f"Generated {token_count} tokens in {elapsed:.2f}s ({tok_rate:.2f} tok/s)")

    elif args.command == "chat":
        import sys
        import time
        from llmrt.execution.causal_lm import CausalLM

        budget_bytes = int(args.budget_gb * 1024 * 1024 * 1024)
        kv_budget_bytes = int(args.kv_budget_mb * 1024 * 1024) if args.kv_budget_mb else None

        print(f"=== llmrt interactive chat ===")
        print(f"Model: {args.model}")
        q_info = f" | Quantization: INT{args.quant_bits}" if args.quantize else ""
        print(f"Memory Budget: {args.budget_gb:.2f} GB | KV Budget: {args.kv_budget_mb:.1f} MB | Mode: {args.mode}{q_info}")
        print("Type /exit or /quit to end the chat, or /reset to clear history.\n")

        model = CausalLM.from_pretrained(
            args.model,
            device_capacity_bytes=budget_bytes,
            kv_budget_bytes=kv_budget_bytes,
            backend_mode="runtime_mlx",
            execution_mode=args.mode,
            enable_prefetch=True,
            prefetch_lookahead=1,
            quantize_weights=args.quantize,
            quant_bits=args.quant_bits,
            quantize_kv=getattr(args, "quantize_kv", False),
            kv_quant_bits=getattr(args, "kv_bits", 8),
            enable_attention_sink=args.infinite_stream,
            sink_tokens=args.sink_tokens,
            sliding_window_size=args.window_size,
        )

        while True:
            try:
                user_input = input("\nYou > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting chat.")
                break

            if not user_input:
                continue
            if user_input in ("/exit", "/quit", "exit", "quit"):
                print("Goodbye!")
                break
            if user_input == "/reset":
                model.reset()
                print("Context reset.")
                continue

            if "llama" in args.model.lower():
                prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{user_input}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            elif "qwen" in args.model.lower():
                prompt = f"<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
            else:
                prompt = f"User: {user_input}\nAssistant:"

            print("Assistant > ", end="", flush=True)
            t0 = time.perf_counter()
            token_count = 0
            if args.speculative:
                gen_stream = model.generate_speculative_stream(
                    prompt,
                    max_new_tokens=args.max_tokens,
                    draft_k=args.speculative_k,
                )
            else:
                gen_stream = model.generate_stream(
                    prompt,
                    max_new_tokens=args.max_tokens,
                    use_batched_prefill=False,
                    repetition_penalty=args.repetition_penalty,
                )

            for chunk in gen_stream:
                if any(eos_tag in chunk for eos_tag in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>")):
                    break
                sys.stdout.write(chunk)
                sys.stdout.flush()
                token_count += 1
            elapsed = time.perf_counter() - t0
            tok_rate = token_count / elapsed if elapsed > 0 else 0
            print(f"\n[{token_count} tokens, {tok_rate:.1f} tok/s]")

    elif args.command in ("serve", "ui"):
        from llmrt.server.app import ServerConfig, run_server

        budget_bytes = int(args.budget_gb * 1024 * 1024 * 1024)
        kv_budget_bytes = int(args.kv_budget_mb * 1024 * 1024) if args.kv_budget_mb else None
        lazy_load = (args.command == "ui" and not getattr(args, "autoload", False))

        cfg = ServerConfig(
            host=args.host,
            port=args.port,
            model_path=args.model,
            device_capacity_bytes=budget_bytes,
            kv_budget_bytes=kv_budget_bytes,
            execution_mode=args.mode,
            quantize_weights=args.quantize,
            quant_bits=args.quant_bits,
            quantize_kv=getattr(args, "quantize_kv", False),
            kv_quant_bits=getattr(args, "kv_bits", 8),
            speculative=args.speculative,
            speculative_k=args.speculative_k,
            enable_attention_sink=args.infinite_stream,
            sink_tokens=args.sink_tokens,
            sliding_window_size=args.window_size,
            repetition_penalty=getattr(args, "repetition_penalty", 1.15),
            api_key=args.api_key or os.getenv("LLMRT_API_KEY"),
            allow_unauthenticated=getattr(args, "allow_unauthenticated", False),
            lazy_load=lazy_load,
        )
        open_browser = getattr(args, "open_browser", False) if args.command == "ui" else False
        run_server(cfg, open_browser=open_browser)

    elif args.command == "pull":
        from llmrt.models.hf_downloader import HFDownloadManager, DEFAULT_ALLOW_PATTERNS
        from huggingface_hub import snapshot_download

        print(f"📦 Downloading {args.repo_id} from Hugging Face Hub...")
        dest = HFDownloadManager.resolve_destination(args.repo_id, args.dest)
        print(f"📁 Destination: {dest}")
        snapshot_download(
            repo_id=args.repo_id,
            local_dir=dest,
            allow_patterns=DEFAULT_ALLOW_PATTERNS,
            max_workers=4,
        )
        print(f"\n✅ Successfully downloaded {args.repo_id} to {dest}")
        try:
            from llmrt.models.hf_resolver import HFModelResolver
            HFModelResolver.resolve(dest)
        except Exception:
            pass

    elif args.command == "launch":
        import shutil

        base_url = f"http://{args.host}:{args.port}"
        api_key = args.api_key or os.getenv("LLMRT_API_KEY") or "llmrt"
        extra = [a for a in (args.extra_args or []) if a != "--"]
        env = os.environ.copy()

        if args.client == "claude":
            binary = shutil.which("claude")
            if not binary:
                print("❌ 'claude' CLI not found in PATH.", file=sys.stderr)
                sys.exit(1)
            env["ANTHROPIC_BASE_URL"] = base_url
            env["ANTHROPIC_API_KEY"] = api_key
            if args.model:
                env["ANTHROPIC_MODEL"] = args.model
            os.execvpe(binary, [binary, *extra], env)
        elif args.client == "codex":
            binary = shutil.which("codex")
            if not binary:
                print("❌ 'codex' CLI not found in PATH.", file=sys.stderr)
                sys.exit(1)
            env["OPENAI_BASE_URL"] = f"{base_url}/v1"
            env["OPENAI_API_KEY"] = api_key
            cmd = [binary]
            if args.model:
                cmd.extend(["--model", args.model])
            cmd.extend(extra)
            os.execvpe(binary, cmd, env)
        elif args.client == "codex_app":
            env["OPENAI_BASE_URL"] = f"{base_url}/v1"
            env["OPENAI_API_KEY"] = api_key
            os.execvpe("open", ["open", "-a", "Codex", *extra], env)


if __name__ == "__main__":
    main()

