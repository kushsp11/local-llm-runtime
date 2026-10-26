# Runtime Roadmap

## M0 — Storage + memory proof
- [x] Random-access tensor store
- [x] Tensor manifest
- [x] Byte-budgeted RAM cache
- [x] I/O statistics
- [ ] Benchmark harness

## M1 — Predictive I/O
- Async reads
- Sequential execution-window prefetch
- Prefetch queue
- I/O latency metrics
- Cache policy experiments

## M2 — Model execution
- Parse a real model format
- Build execution graph
- CPU reference execution
- MLX backend

## M3 — Accelerator-aware memory
- Unified-memory accounting
- GPU residency tracking
- Tensor promotion/eviction
- Compute/I/O overlap

## M4 — Long-running runtime
- KV cache manager
- Prefix cache
- Multi-request scheduler
- Backpressure

## M5 — Distributed extension
- Worker registration
- Resource manager
- Model/tensor locality
- Multi-node storage/compute
