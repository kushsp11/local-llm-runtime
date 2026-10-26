# M8 Memory Policy — Arbitration Between Weights, KV Cache, and Activations

## 1. Overview
The local LLM runtime manages finite device memory across three competing demands:
1. **Model Weights**: Inactive layer weights, prefetched layer weights, and currently executing layer weights.
2. **Key-Value (KV) Cache**: Historical token context across 30 decoder layers, growing linearly with sequence length.
3. **Temporary Activations**: Intermediate tensors (normed vectors, projection outputs, attention logits, MLP intermediate hidden states).

---

## 2. Priority Hierarchy

Under memory pressure, candidates are evicted according to the following strict priority order (lowest priority evicted first):

```text
Priority 0 (First to Evict) : Prefetched, unused upcoming layer weights
Priority 1                   : Inactive, unpinned weights from past layers
Priority 2                   : Older KV cache blocks (distant history)
Priority 3 (Protected)      : Recent KV cache blocks (most recent tokens)
Priority 4 (Pinned)         : Currently executing layer weights
Priority 5 (Pinned)         : Current attention input & temporary activations
```

### Rationale:
- **Weights vs KV Tradeoff**: Model weights can always be re-read from SSD or host RAM cache at static byte offsets. KV cache entries are dynamically generated; if evicted from device, they must be preserved in host RAM.
- **KV Locality**: Attention over causal history requires access to all tokens up to the current position. While all tokens are attended to in standard full causal attention, older blocks can be staged out to host RAM if device budget is strictly constrained, and reloaded on demand when the layer executes attention.
- **Pinning Safety**: Any tensor actively participating in the current kernel or layer computation (e.g. pinned weight buffer, current Q/K/V buffers) cannot be evicted until execution of that kernel completes.

---

## 3. KV Granularity & Chunking

- **Block Size ($B$)**: 16 tokens per block.
- **Per-Block Shape**:
  - $K$: $[N_{\text{kv\_heads}}, B, D_{\text{head}}]$
  - $V$: $[N_{\text{kv\_heads}}, B, D_{\text{head}}]$
- For SmolLM2-135M ($N_{\text{kv\_heads}}=3$, $D_{\text{head}}=64$, BF16):
  $$\text{Bytes per Block} = 2 \times 3 \times 16 \times 64 \times 2 = 12,288\text{ bytes (12 KB)}$$
- Across 30 layers, 16 tokens consume:
  $$30 \times 12\text{ KB} = 368.64\text{ KB}$$
- 1,024 tokens consume:
  $$\frac{1024}{16} \times 368.64\text{ KB} = 23.04\text{ MB}$$

---

## 4. Eviction & Reload Protocol

1. **Eviction**:
   - When resident KV memory exceeds `kv_budget_bytes`, the `KVResidencyManager` identifies unpinned resident KV blocks with the lowest access timestamps.
   - The device buffer (`mx.array`) is serialized to host memory (`bytes(memoryview(arr))`).
   - The device handle is released (`None`), decrementing `kv_resident_bytes` and incrementing `kv_evicted_bytes`.
2. **Reload**:
   - Before attention executes for layer $L$, all blocks for layer $L$ are verified.
   - Any block in `HOST` state is re-allocated into device memory from host bytes (`mx.array(memview).view(dtype)`), incrementing `kv_reloaded_bytes`.
   - The reloaded blocks are evaluated (`mx.eval`) and concatenated for the attention kernel.
3. **Restoration Verification**:
   - Reloaded tensors are numerically identical to the pre-eviction arrays (bit-exact round-trip).
