# M8 Architecture Notes — KV Memory Management & Residency

## Current State Analysis (Pre-M8 / Post-M7)

### 1. KV Lifecycle in Post-M7 Runtime
In the post-M7 runtime, autoregressive decoding follows this lifecycle for each token $t$:
```text
Token ID
   ↓
model.embed_tokens.weight lookup via MemoryManager (staged into DeviceCache)
   ↓
For layer L = 0 .. 29:
   input_layernorm.weight (DeviceCache) → RMSNorm
   q_proj, k_proj, v_proj (DeviceCache) → Q, K, V projections
   RoPE applied to Q[L] and K[L] at position offset `pos_id`
   append rotated K[L] and unrotated V[L] to layer's KVCache:
       self._k = mx.concatenate([self._k, k_new], axis=1)
       self._v = mx.concatenate([self._v, v_new], axis=1)
       mx.eval(self._k)
       mx.eval(self._v)
   k_full, v_full = self.kv_cache.get()
   scaled_dot_product_attention(q_rot, k_full, v_full)
   o_proj, residual, post_attention_layernorm, mlp (gate/up/down)
   output of layer L fed to layer L+1
```

### 2. Architectural Gaps in Pre-M8 KV Implementation
1. **Unmanaged Allocation**: `KVCache` allocates `mx.array` directly in MLX unified memory. It bypasses `DeviceCache` and `DeviceMemoryManager`.
2. **Invisible to Budget**: `DeviceCache` only tracks weight buffers registered via `DeviceMemoryManager.get_buffer()`. If `capacity_bytes` is set to 80 MB, weights evict each other to fit inside 80 MB, but the KV cache allocates additional unified memory completely untracked.
3. **No Eviction or Tiering**: Once appended, K and V tensors remain resident on device forever until explicit `reset()`. There is no mechanism to evict older KV blocks to host memory when memory pressure occurs.
4. **Lack of Granularity**: K and V grow token-by-token via concatenation (`mx.concatenate`), leading to memory churn and reallocation on every single step rather than structured block management.
5. **No Telemetry**: The runtime cannot report `kv_resident_bytes`, `kv_evicted_bytes`, `kv_reloaded_bytes`, or total composite memory footprint (`weights_resident + kv_resident + activations`).

---

## M8 Target Architecture

### 1. KV Granularity: Layer × Block Paging
Instead of a single monolithic or growing array, KV state is partitioned into uniform blocks:
- **Block Size**: $B = 16$ or $32$ tokens per block.
- **KV Block Key**: `(layer_idx, block_idx)`.
- **Dimensions per Block**:
  - $K$: `[num_kv_heads, block_size, head_dim]` (e.g. `[3, 16, 64]` = 3,072 elements = 6,148 bytes in BF16).
  - $V$: `[num_kv_heads, block_size, head_dim]` (6,148 bytes in BF16).
  - Total block size = 12,288 bytes per layer block.

### 2. KV Residency Model: Two-Tier Storage
- **Tier 1 (Device Memory / MLX Unified Memory)**: Active blocks held as evaluated `mx.array`s.
- **Tier 2 (Host Memory / Backing RAM)**: Inactive or evicted blocks serialized as host byte arrays (`bytes` / `memoryview`).
- **Residency States**:
  - `DEVICE`: resident in device memory, ready for attention.
  - `HOST`: resident in host RAM, evicted from device.
  - `IN_FLIGHT`: undergoing host ↔ device transfer.

### 3. Unified Memory Accounting & Budget Coordination
`DeviceMemoryManager` and `KVResidencyManager` coordinate under a shared or partitionable device budget:
$$\text{Total Device Resident Bytes} = \text{Resident Weights} + \text{Resident KV} + \text{Activations}$$
Under memory pressure:
1. Currently executing layer weights are pinned.
2. Active KV blocks required for the current attention step are pinned or loaded.
3. Inactive weights or older KV blocks are evicted according to LRU / distance policy.
4. When attention executes, any required KV blocks not resident on device are reloaded from host memory.
