# M12 Kernel Analysis & Optimization Architecture

## 1. Current M11 Kernel Architecture (`paged_attention_page_step`)

In M11, the native Metal paged attention kernel is structured as:

```text
Host (Python) Loop across N Pages:
  For each page p in pages:
    1. Convert K_device, V_device to float32 mx.array
    2. Convert K, V into raw byte payloads
    3. Allocate new MTLBuffer(Q), MTLBuffer(K_page), MTLBuffer(V_page)
    4. Allocate new MTLBuffer(params), MTLBuffer(out_m), MTLBuffer(out_l), MTLBuffer(out_o)
    5. Create MTLCommandBuffer
    6. Create MTLComputeCommandEncoder
    7. Bind 7 buffer slots
    8. Dispatch grid of size [num_heads, 1, 1] with threadgroup [min(num_heads, 32), 1, 1]
    9. endEncoding()
   10. commit() and waitUntilCompleted()  <-- Synchronous blocking round-trip!
   11. Read back m_raw, l_raw, o_raw via buffer_contents()
   12. In Python: update running_m, running_l, running_out with math.exp() recurrence
```

## 2. Inefficiencies in M11 Design

1. **Host-Side Dispatch Multiplicity**:
   - For a context length of 1024 tokens with block size 16, there are 64 physical pages.
   - For 30 decoder layers, single-token decode performs $64 \times 30 = 1,920$ separate Metal command buffer creations, encodings, commits, waits, and buffer allocations.
   - Each page round-trip costs $\sim 250\text{--}400\ \mu\text{s}$, leading to $29\text{--}30\text{ ms}$ decode attention latency at 1024 tokens.

2. **Per-Page Memory Re-allocations**:
   - Every single page re-allocates temporary `MTLBuffer` instances for K, V, output accumulators, and parameter structs instead of referencing persistent or batched memory.

3. **Scalar Kernel Inner Loop**:
   - Each thread computes dot product along dimension $D=64$ using a simple scalar loop:
     ```metal
     for (uint d = 0; d < D; d++) dot += Q[...] * K[...];
     ```
   - Hardware SIMD vector registers (e.g. `float4` / `simdgroup_matrix`) are not leveraged.

4. **Synchronous CPU-GPU Bouncing**:
   - Online softmax reduction is performed in Python host code between page dispatches, stalling the GPU pipeline on every page boundary.

## 3. M12 Optimization Strategy

1. **Fused Multi-Page Dispatch (`fused_paged_attention`)**:
   - Bind all active physical pages into a contiguous or indexed page-table buffer.
   - Launch a **single compute grid** over the entire KV sequence or page table.
   - Accumulate online softmax **entirely on the GPU** within threadgroup memory / registers across all pages.
   - Eliminate the host loop and $N$ individual command buffer submissions.

2. **SIMD-Group Matrix & Vectorized Access**:
   - Evaluate `metal::simdgroup_matrix` / `simdgroup_multiply_accumulate` or vectorized `float4` SIMD reduction for the $64$-dim head dot product.
   - Verify device capability on Apple M5 Pro / Apple Silicon.

3. **MTLSharedEvent**:
   - Replace blocking `waitUntilCompleted` on staging transfers with `MTLSharedEvent` signal/wait pairs between command queues.
