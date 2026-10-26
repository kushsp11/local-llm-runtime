# M10 Memory Policy & Transfer Priority

## 1. Memory Budget Concepts & Hierarchy
In local LLM execution under constrained physical memory, we distinguish three separate memory dimensions:
1. **Weight Residency Budget (`weight_capacity_bytes`)**:
   Maximal device memory allocated for static neural network weights (managed by `DeviceMemoryManager`).
2. **KV Residency Budget (`kv_budget_bytes`)**:
   Maximal device memory allocated for dynamic key-value cache pages across all layers (managed by `KVResidencyManager`).
3. **Total Unified Memory Accounting (`peak_process_bytes`)**:
   Total resident bytes across weights, active KV pages, in-flight transfer staging buffers, temporary activation tensors, and process runtime overhead.

> **Distinction Note**: Reporting an "80 MB weights + 150 KB KV" configuration denotes the individual residency quotas for model parameters and KV blocks respectively; it is distinct from process peak memory, which accounts for activation buffers and backend unified memory allocations.

---

## 2. In-Flight vs Resident Memory Accounting
Memory managers must strictly track in-flight transfers separately from committed resident memory:
* `resident_bytes`: Bytes currently resident in device memory and ready for immediate computation.
* `pending_reload_bytes`: Bytes scheduled for reload from host RAM, not yet committed to device cache.
* `pending_evict_bytes`: Bytes scheduled for eviction, still holding device memory until transfer completion.
* `transfer_inflight_bytes`: Memory actively in transit across background transfer workers.

When admitting new transfers, the manager computes headroom as:
$$\text{effective\_resident} = \text{resident\_bytes} + \text{pending\_reload\_bytes} - \text{pending\_evict\_bytes}$$

---

## 3. Transfer Priority Arbitration
Under joint memory pressure between weights and KV pages, the runtime enforces a deterministic 4-tier transfer priority policy:

1. **Priority 1: Currently-Needed KV (`DEMAND_KV`)**
   - KV pages required for the currently executing layer's attention operation.
   - Blocking/synchronous wait if not already preloaded. Must never be evicted during layer execution (enforced via pinning).
2. **Priority 2: Currently-Needed Weights (`DEMAND_WEIGHT`)**
   - Weights required for the active layer's current forward operation (RMSNorm, GEMM).
   - High priority demand transfer.
3. **Priority 3: Future KV (`PREFETCH_KV`)**
   - KV pages required for upcoming layers (e.g. layer $L+1$ in double buffering) or upcoming prefill chunks.
   - Pipelined asynchronously while Priority 1 compute is running.
4. **Priority 4: Future Weights (`PREFETCH_WEIGHT`)**
   - Execution-aware weight prefetching for lookahead layers scheduled by `TensorDependencyPlanner`.

---

## 4. Eviction Policy
When `effective_resident` exceeds `kv_budget_bytes`:
1. **Unpinned pages only**: Pinned pages (currently active in computation or actively in-flight) are strictly immune to eviction.
2. **LRU ordering**: Candidate pages with the oldest `last_access_time` are selected.
3. **Async writeback**: Pages transition to `EVICT_PENDING` $\rightarrow$ `EVICTING` $\rightarrow$ `HOST`, freeing device memory upon completion.
