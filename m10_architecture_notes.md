# M10 Architecture Notes — Asynchronous Double-Buffered KV Transfers

## 1. Current State in M8/M9 (Synchronous KV Transfers)
In M8 and M9, KV blocks are discrete pages (`KVBlock`, typically 16 tokens) managed by `KVResidencyManager`.
When physical device memory limits are enforced via `kv_budget_bytes`, the execution pattern is synchronous and serialized immediately prior to layer attention:

```text
Layer L Attention:
  ensure_layer_resident(L)
    ↓
  Calculate needed_bytes
    ↓
  enforce_budget(needed_bytes) -> synchronous eviction loop (evict_to_host())
    ↓
  For each missing page:
    b.reload_to_device() -> synchronous reload loop
    ↓
  Wait/Finished
    ↓
  paged_attention()
```

### Bottlenecks of the Synchronous Design:
1. **Serialized Transfer & Compute**: While host-device memory copies occur (or SSD/RAM staging if evicted to disk/host RAM), compute execution is completely idle.
2. **Submit == Wait**: There is no separation between requesting that a page be made resident and waiting for its physical availability.
3. **No Working Set Pipelining**: Processing layer $L$ could proceed while simultaneously transferring pages required for layer $L+1$ (or chunk $C+1$).

---

## 2. Target M10 Design: Asynchronous Double-Buffered KV Transfers

The core objective of M10 is enabling overlap between **transformer computation** and **KV memory transfers** (both reload and eviction):

```text
Compute on KV Working Set A (e.g. Layer L or Chunk C)
        │
        ├──────────────► async reload KV Working Set B (e.g. Layer L+1 or Chunk C+1)
        │
        ▼
Compute on Working Set B
        │
        ├──────────────► async eviction/writeback Working Set A
        │
        ▼
Compute on Working Set A
```

### Key Architectural Invariants:
1. **Separate Submit and Wait**:
   ```python
   future = kv_manager.prefetch_page(page_id)  # or prefetch_layer(layer_idx)
   # ... compute other independent operations ...
   block = kv_manager.wait_for_page(page_id)     # or ensure_layer_resident(layer_idx)
   ```
2. **Deterministic State Machine**:
   Every `KVBlock` has an explicit lifecycle:
   - `HOST`: Data serialised in host RAM buffer.
   - `RELOAD_PENDING`: Reload requested and placed in async transfer queue.
   - `RELOADING`: Transfer worker actively deserializing and creating MLX device buffer.
   - `DEVICE`: Fully resident on device memory and ready for immediate computation.
   - `EVICT_PENDING`: Marked for eviction to make headroom.
   - `EVICTING`: Transfer worker actively serializing device buffer to host RAM.
3. **Duplicate Request Suppression (Deduplication)**:
   Concurrent or redundant calls to `prefetch_page(page_id)` return the existing in-flight future rather than spawning duplicate transfers.
4. **Double Buffering Working Sets**:
   At least two working sets (Buffer A and Buffer B) alternate compute and transfer stages.
5. **Event Tracing & Overlap Metric**:
   Trace intervals for `COMPUTE_START/END`, `KV_RELOAD_START/END`, and `KV_EVICT_START/END` to quantify real overlap:
   $$\text{hidden\_transfer\_ratio} = \frac{\text{overlap\_time}}{\text{total\_transfer\_time}}$$
6. **Controlled Latency Injection**:
   Optional `kv_reload_delay_ms` / `kv_evict_delay_ms` parameters for controlled evaluation of latency hiding across synthetic delays without affecting real hardware profiling.
