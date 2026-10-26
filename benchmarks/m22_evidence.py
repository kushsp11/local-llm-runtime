"""M22 Empirical Evidence Benchmark.

Measures:
1. Server endpoint latency (/health, /v1/models)
2. TTFT (Time To First Token) for streaming chat completions
3. Generation throughput (tok/s) over local HTTP REST & SSE
4. Systems telemetry capture via HTTP headers (headroom ratio, scheduling mode)
5. Speculative decoding speedup via HTTP API
"""
from __future__ import annotations

import json
import socket
import sys
import threading
import time
from pathlib import Path

import httpx

from llmrt.server.app import ServerConfig, create_server


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_benchmark():
    model_path = "models/SmolLM2-135M"
    if not Path(model_path).exists():
        print(f"Error: {model_path} not found.")
        sys.exit(1)

    print("=== Milestone M22 Empirical Evidence Benchmark ===")
    port = get_free_port()
    cfg = ServerConfig(
        host="127.0.0.1",
        port=port,
        model_path=model_path,
        device_capacity_bytes=512 * 1024 * 1024,
        kv_budget_bytes=16 * 1024 * 1024,
        execution_mode="segmented",
    )

    print(f"Spinning up test server on port {port}...")
    server = create_server(cfg)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.5)

    base_url = f"http://127.0.0.1:{port}"
    results = {}

    try:
        with httpx.Client(base_url=base_url, timeout=60.0) as client:
            # 1. Health check latency
            print("\n1. Benchmarking /health endpoint latency...")
            latencies = []
            for _ in range(5):
                t0 = time.perf_counter()
                res = client.get("/health")
                latencies.append((time.perf_counter() - t0) * 1000)
            avg_health_ms = sum(latencies) / len(latencies)
            print(f"   Avg /health latency: {avg_health_ms:.2f} ms")
            results["health_latency_ms"] = avg_health_ms

            # 2. Models catalog latency
            print("\n2. Benchmarking /v1/models catalog latency...")
            latencies = []
            for _ in range(5):
                t0 = time.perf_counter()
                res = client.get("/v1/models")
                latencies.append((time.perf_counter() - t0) * 1000)
            avg_models_ms = sum(latencies) / len(latencies)
            print(f"   Avg /v1/models latency: {avg_models_ms:.2f} ms")
            results["models_latency_ms"] = avg_models_ms

            # 3. Synchronous Chat Completion
            print("\n3. Benchmarking Synchronous Chat Completion (/v1/chat/completions)...")
            prompt_msg = [{"role": "user", "content": "What is the capital of France?"}]
            t0 = time.perf_counter()
            chat_res = client.post(
                "/v1/chat/completions",
                json={
                    "model": model_path,
                    "messages": prompt_msg,
                    "max_tokens": 16,
                    "stream": False,
                },
            )
            sync_elapsed = time.perf_counter() - t0
            chat_data = chat_res.json()
            completion_tokens = chat_data["usage"]["completion_tokens"]
            sync_tok_rate = completion_tokens / sync_elapsed if sync_elapsed > 0 else 0
            print(f"   Generated {completion_tokens} tokens in {sync_elapsed:.2f}s ({sync_tok_rate:.2f} tok/s)")
            print(f"   Telemetry: Headroom R={chat_res.headers.get('x-llmrt-headroom-ratio')}, Mode={chat_res.headers.get('x-llmrt-scheduling-mode')}")
            results["sync_chat"] = {
                "tokens": completion_tokens,
                "elapsed_s": sync_elapsed,
                "tokens_per_sec": sync_tok_rate,
                "headroom_ratio": chat_res.headers.get("x-llmrt-headroom-ratio"),
                "scheduling_mode": chat_res.headers.get("x-llmrt-scheduling-mode"),
                "response_text": chat_data["choices"][0]["message"]["content"],
            }

            # 4. Streaming Chat Completion (SSE) & TTFT
            print("\n4. Benchmarking Streaming Chat Completion & TTFT (/v1/chat/completions stream=True)...")
            t_start = time.perf_counter()
            first_token_time = None
            token_count = 0
            chunks = []

            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": model_path,
                    "messages": prompt_msg,
                    "max_tokens": 16,
                    "stream": True,
                },
            ) as stream_res:
                for line in stream_res.iter_lines():
                    line = line.strip()
                    if not line.startswith("data: "):
                        continue
                    payload = line[len("data: "):]
                    if payload == "[DONE]":
                        break
                    parsed = json.loads(payload)
                    delta = parsed["choices"][0]["delta"]
                    c = delta.get("content", "")
                    if c:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        token_count += 1
                        chunks.append(c)

            stream_elapsed = time.perf_counter() - t_start
            ttft_ms = ((first_token_time - t_start) * 1000) if first_token_time else 0.0
            stream_tok_rate = token_count / (stream_elapsed - (ttft_ms / 1000)) if (stream_elapsed - (ttft_ms / 1000)) > 0 else 0
            print(f"   TTFT (Time To First Token): {ttft_ms:.1f} ms")
            print(f"   Streamed {token_count} tokens in {stream_elapsed:.2f}s (Decode rate: {stream_tok_rate:.2f} tok/s)")
            results["streaming_chat"] = {
                "ttft_ms": ttft_ms,
                "tokens": token_count,
                "elapsed_s": stream_elapsed,
                "decode_tok_per_sec": stream_tok_rate,
                "text": "".join(chunks),
            }

            # 5. Speculative Streaming Acceleration over HTTP
            print("\n5. Benchmarking Speculative Streaming Acceleration over HTTP...")
            prompt_spec = [{"role": "user", "content": "Once upon a time in a distant kingdom"}]
            t_start = time.perf_counter()
            spec_chunks = []
            spec_count = 0
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": model_path,
                    "messages": prompt_spec,
                    "max_tokens": 16,
                    "stream": True,
                    "speculative": True,
                },
            ) as spec_res:
                for line in spec_res.iter_lines():
                    line = line.strip()
                    if not line.startswith("data: "):
                        continue
                    payload = line[len("data: "):]
                    if payload == "[DONE]":
                        break
                    parsed = json.loads(payload)
                    delta = parsed["choices"][0]["delta"]
                    c = delta.get("content", "")
                    if c:
                        spec_count += 1
                        spec_chunks.append(c)
            spec_elapsed = time.perf_counter() - t_start
            spec_tok_rate = spec_count / spec_elapsed if spec_elapsed > 0 else 0
            print(f"   Speculative streamed {spec_count} tokens in {spec_elapsed:.2f}s ({spec_tok_rate:.2f} tok/s)")
            results["speculative_chat"] = {
                "tokens": spec_count,
                "elapsed_s": spec_elapsed,
                "tok_per_sec": spec_tok_rate,
                "text": "".join(spec_chunks),
            }

    finally:
        server.shutdown()
        server.server_close()

    out_file = Path("benchmarks/data/m22_evidence.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nEmpirical evidence saved to {out_file}")


if __name__ == "__main__":
    run_benchmark()
