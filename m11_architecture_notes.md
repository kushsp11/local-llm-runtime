# M11 Architecture Notes — Native Metal Execution & Transfer Backend

## 1. Unified Memory Reality on Apple Silicon
A critical architectural constraint in designing Apple Silicon runtimes is that host CPU and Apple GPU share a single physical pool of unified LPDDR memory:
* There is no discrete PCIe bus.
* There is no high-latency host-to-device (H2D) or device-to-host (D2H) DMA transfer across a separate GPU bus.
* When tensors transition between "host" and "device" in this runtime:
  - **Weights**: Model files in Safetensors are parsed; raw tensor bytes are staged into Host RAM (`bytearray` or `memoryview`) and transferred into device memory. In MLX, `mx.array` wraps unified memory.
  - **KV Cache**: `KVBlock.evict_to_host()` serializes MLX array buffers into Python `bytes` in host memory to satisfy `kv_budget_bytes`, while `reload_to_device()` deserializes Python bytes into `mx.array` device tensors.

Therefore, transfers in this runtime are **unified-memory residency, serialization, and array allocation operations**, not PCIe bus transfers.

---

## 2. MLX Memory Layout & Metal Buffer Interoperability
1. **MLX Allocations**:
   MLX allocates unified memory managed by its internal allocator.
2. **Buffer Protocol**:
   MLX arrays implement the Python Buffer Protocol (`PyObject_GetBuffer`). A direct pointer to the underlying contiguous memory buffer can be obtained via C-API without memory copies.
3. **Metal Zero-Copy (`newBufferWithBytesNoCopy`)**:
   Metal supports zero-copy `MTLBuffer` creation from existing pointers via `-[MTLDevice newBufferWithBytesNoCopy:length:options:deallocator:]`. However, Apple Metal requires the pointer to be strictly page-aligned (4,096 or 16,384 bytes). Sub-allocations within MLX heap slabs may not satisfy page alignment.
4. **Metal Shared Storage (`MTLResourceStorageModeShared`)**:
   Allocating `MTLBuffer` with `MTLResourceStorageModeShared` allows both CPU and GPU to read and write the same physical cache-coherent memory without any copying.

---

## 3. Native Metal Scheduling vs Python Execution
* **M10 Scheduling**: Relied on `ThreadPoolExecutor` and Python thread synchronization to overlap CPU-driven array reload with MLX asynchronous dispatch.
* **M11 Native Metal Layer**:
  - `MetalExecutionBackend` acts as a peer to `AppleSiliconDeviceBackend` and `SimulatedDeviceBackend`.
  - Coordinates `MTLDevice`, `MTLCommandQueue`, `MTLCommandBuffer`, and `MTLComputePipelineState`.
  - Enables explicit command buffer submission, completion handlers, and command-buffer level synchronization (`commit`, `waitUntilCompleted`, and callback signaling).

---

## 4. Scope of Native Metal Kernels in M11
* **Paged Attention Compute Kernel**:
  A native Metal compute shader (`.metal`) executing single-token query against paged Key/Value blocks with online softmax accumulation in FP32 and Grouped-Query Attention (GQA, 9:3 ratio).
* **Safe Fallback**:
  The proven MLX implementation is maintained as the production reference and fallback, selectable via configuration (`attention_backend="mlx"` vs `"metal"`).
