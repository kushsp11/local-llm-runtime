"""M11 — Native Apple Silicon Metal Execution & Command Scheduling Backend.

Provides:
- MetalDevice: Low-level wrapper around Apple Metal Framework via libobjc & ctypes
- MetalCommandScheduler: Explicit command queue, command buffer, encoder, and completion management
- MetalExecutionBackend: DeviceBackend implementation leveraging Metal command queues and compute pipelines
- Paged attention Metal compute kernel with online softmax and Grouped-Query Attention (GQA)
"""
from __future__ import annotations

import ctypes
import logging
import math
from pathlib import Path
import struct
import time
from typing import Any, Callable

from llmrt.device.buffer import DeviceBackend, DeviceBuffer, DeviceMemoryError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metal Objective-C / C-API Binding Layer
# ---------------------------------------------------------------------------

class MTLSize(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_size_t),
        ("height", ctypes.c_size_t),
        ("depth", ctypes.c_size_t),
    ]


class MetalDevice:
    """Encapsulates system MTLDevice, library compilation, and resource creation."""

    def __init__(self) -> None:
        try:
            self._libobjc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.dylib")
            self._libmetal = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Metal.framework/Metal")
            self._libcf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        except Exception as e:
            raise RuntimeError(f"Failed to load macOS Metal/ObjC frameworks: {e}")

        # Core functions
        self._sel_registerName = self._libobjc.sel_registerName
        self._sel_registerName.restype = ctypes.c_void_p
        self._sel_registerName.argtypes = [ctypes.c_char_p]

        self._CFStringCreateWithCString = self._libcf.CFStringCreateWithCString
        self._CFStringCreateWithCString.restype = ctypes.c_void_p
        self._CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        self._kCFStringEncodingUTF8 = 0x08000100

        MTLCreateSystemDefaultDevice = self._libmetal.MTLCreateSystemDefaultDevice
        MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        MTLCreateSystemDefaultDevice.argtypes = []

        self.device = MTLCreateSystemDefaultDevice()
        if not self.device:
            raise RuntimeError("Metal is not supported or no system default Metal device was found.")

        # Message dispatch helpers
        self._msg_ptr = ctypes.cast(self._libobjc.objc_msgSend, ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p))
        self._msg_str = ctypes.cast(self._libobjc.objc_msgSend, ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p))
        self._msg_void = ctypes.cast(self._libobjc.objc_msgSend, ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p))

        name_ns = self._msg_ptr(self.device, self._sel("name"))
        name_bytes = self._msg_str(name_ns, self._sel("UTF8String"))
        self.device_name = name_bytes.decode("utf-8") if name_bytes else "Unknown Apple Metal Device"

    def _sel(self, name: str) -> ctypes.c_void_p:
        return self._sel_registerName(name.encode("utf-8"))

    def _cf_str(self, text: str) -> ctypes.c_void_p:
        return self._CFStringCreateWithCString(None, text.encode("utf-8"), self._kCFStringEncodingUTF8)

    def new_command_queue(self) -> ctypes.c_void_p:
        queue = self._msg_ptr(self.device, self._sel("newCommandQueue"))
        if not queue:
            raise RuntimeError("Failed to create Metal command queue.")
        return queue

    def new_buffer_with_bytes(self, data: bytes) -> ctypes.c_void_p:
        msg = ctypes.cast(
            self._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t)
        )
        # MTLResourceStorageModeShared = 0
        buf = msg(self.device, self._sel("newBufferWithBytes:length:options:"), data, len(data), 0)
        if not buf:
            raise RuntimeError(f"Failed to allocate Metal buffer of size {len(data)} bytes.")
        return buf

    def new_buffer_with_length(self, length: int) -> ctypes.c_void_p:
        msg = ctypes.cast(
            self._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
        )
        buf = msg(self.device, self._sel("newBufferWithLength:options:"), length, 0)
        if not buf:
            raise RuntimeError(f"Failed to allocate Metal buffer of length {length} bytes.")
        return buf

    def buffer_contents(self, buffer: ctypes.c_void_p, length: int) -> bytes:
        ptr = self._msg_ptr(buffer, self._sel("contents"))
        if not ptr:
            raise RuntimeError("Cannot read NULL contents pointer from MTLBuffer")
        return bytes(ctypes.string_at(ptr, length))

    def compile_library(self, source_code: str) -> ctypes.c_void_p:
        cf_src = self._cf_str(source_code)
        msg = ctypes.cast(
            self._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
        )
        err = ctypes.c_void_p()
        lib = msg(self.device, self._sel("newLibraryWithSource:options:error:"), cf_src, None, ctypes.byref(err))
        if not lib:
            raise RuntimeError(f"Metal shader source compilation failed. Error handle: {err}")
        return lib

    def new_compute_pipeline_state(self, library: ctypes.c_void_p, function_name: str) -> ctypes.c_void_p:
        cf_fn = self._cf_str(function_name)
        msg_fn = ctypes.cast(
            self._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        )
        fn = msg_fn(library, self._sel("newFunctionWithName:"), cf_fn)
        if not fn:
            raise RuntimeError(f"Function '{function_name}' not found in compiled Metal library.")

        msg_pso = ctypes.cast(
            self._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
        )
        err = ctypes.c_void_p()
        pso = msg_pso(self.device, self._sel("newComputePipelineStateWithFunction:error:"), fn, ctypes.byref(err))
        if not pso:
            raise RuntimeError(f"Failed to create compute pipeline state for '{function_name}'. Error handle: {err}")
        return pso


    def create_shared_event(self) -> ctypes.c_void_p:
        msg = ctypes.cast(
            self._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        )
        event = msg(self.device, self._sel("newSharedEvent"))
        if not event:
            raise RuntimeError("Failed to create MTLSharedEvent.")
        return event

    def get_shared_event_value(self, event: ctypes.c_void_p) -> int:
        msg = ctypes.cast(
            self._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)
        )
        return int(msg(event, self._sel("signaledValue")))


# ---------------------------------------------------------------------------
# Metal Command Scheduler
# ---------------------------------------------------------------------------

class MetalCommandScheduler:
    """Coordinates explicit MTLCommandBuffer submission, dependencies, and synchronization."""

    def __init__(self, metal_device: MetalDevice) -> None:
        self.metal_device = metal_device
        self.queue = metal_device.new_command_queue()
        self.submitted_commands: int = 0
        self.completed_commands: int = 0
        self.submission_latency_total_s: float = 0.0
        self.dependencies: dict[int, list[int]] = {}
        self.completed_buffer_ids: set[int] = set()
        self._next_buf_id: int = 1
        self.trace_events: list[dict[str, Any]] = []

    def create_command_buffer(self) -> tuple[int, ctypes.c_void_p]:
        cmd_buf = self.metal_device._msg_ptr(self.queue, self.metal_device._sel("commandBuffer"))
        if not cmd_buf:
            raise RuntimeError("Failed to create MTLCommandBuffer.")
        buf_id = self._next_buf_id
        self._next_buf_id += 1
        return buf_id, cmd_buf

    def add_dependency(self, buf_id: int, depends_on_buf_id: int) -> None:
        """Enforce that buf_id cannot be submitted until depends_on_buf_id completes."""
        self.dependencies.setdefault(buf_id, []).append(depends_on_buf_id)

    def submit_and_wait(self, buf_id: int, cmd_buf: ctypes.c_void_p) -> float:
        """Submit command buffer and wait synchronously until GPU execution completes."""
        # Check dependencies
        for dep in self.dependencies.get(buf_id, []):
            if dep not in self.completed_buffer_ids:
                raise RuntimeError(f"Dependency violation: command buffer {buf_id} depends on incomplete {dep}")

        t0 = time.perf_counter()
        self.metal_device._msg_void(cmd_buf, self.metal_device._sel("commit"))
        t_submit = time.perf_counter()
        self.metal_device._msg_void(cmd_buf, self.metal_device._sel("waitUntilCompleted"))
        t_done = time.perf_counter()

        self.submitted_commands += 1
        self.completed_commands += 1
        self.completed_buffer_ids.add(buf_id)
        sub_lat = t_submit - t0
        exec_lat = t_done - t_submit
        self.submission_latency_total_s += sub_lat

        self.trace_events.append({
            "command_queue": "MTLCommandQueue_0",
            "command_buffer_id": buf_id,
            "command_encoder": "MTLComputeCommandEncoder",
            "cpu_submit": t0,
            "gpu_start": t_submit,
            "gpu_end": t_done,
            "cpu_wait": t_done,
            "submission_latency_s": sub_lat,
            "duration_s": exec_lat,
        })
        return (t_done - t0)

    def submit_async(self, buf_id: int, cmd_buf: ctypes.c_void_p) -> None:
        """Submit command buffer asynchronously."""
        for dep in self.dependencies.get(buf_id, []):
            if dep not in self.completed_buffer_ids:
                raise RuntimeError(f"Dependency violation: command buffer {buf_id} depends on incomplete {dep}")

        t0 = time.perf_counter()
        self.metal_device._msg_void(cmd_buf, self.metal_device._sel("commit"))
        t_submit = time.perf_counter()
        self.submitted_commands += 1
        self.submission_latency_total_s += (t_submit - t0)

    def wait_until_completed(self, buf_id: int, cmd_buf: ctypes.c_void_p) -> None:
        t0 = time.perf_counter()
        self.metal_device._msg_void(cmd_buf, self.metal_device._sel("waitUntilCompleted"))
        t_done = time.perf_counter()
        self.completed_commands += 1
        self.completed_buffer_ids.add(buf_id)
        self.trace_events.append({
            "command_queue": "MTLCommandQueue_0",
            "command_buffer_id": buf_id,
            "command_encoder": "MTLComputeCommandEncoder",
            "cpu_submit": t0,
            "gpu_start": t0,
            "gpu_end": t_done,
            "cpu_wait": t_done,
            "submission_latency_s": 0.0,
            "duration_s": t_done - t0,
        })

    def encode_signal_shared_event(self, cmd_buf: ctypes.c_void_p, event: ctypes.c_void_p, value: int) -> None:
        msg = ctypes.cast(
            self.metal_device._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)
        )
        msg(cmd_buf, self.metal_device._sel("encodeSignalEvent:value:"), event, value)

    def encode_wait_for_shared_event(self, cmd_buf: ctypes.c_void_p, event: ctypes.c_void_p, value: int) -> None:
        msg = ctypes.cast(
            self.metal_device._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)
        )
        msg(cmd_buf, self.metal_device._sel("encodeWaitForEvent:value:"), event, value)


# ---------------------------------------------------------------------------
# Metal Compute Shader Sources
# ---------------------------------------------------------------------------

PAGED_ATTN_SHADER_SOURCE = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct AttentionParams {
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint group_ratio;
    uint page_tokens;
    float scale;
};

struct FusedAttentionParams {
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint group_ratio;
    uint total_pages;
    float scale;
};

// 1. Baseline per-page step (M11)
kernel void paged_attention_page_step(
    device const float *Q         [[buffer(0)]], // [num_heads, head_dim]
    device const float *K_page    [[buffer(1)]], // [num_kv_heads, page_tokens, head_dim]
    device const float *V_page    [[buffer(2)]], // [num_kv_heads, page_tokens, head_dim]
    device float *out_m           [[buffer(3)]], // [num_heads]
    device float *out_l           [[buffer(4)]], // [num_heads]
    device float *out_o           [[buffer(5)]], // [num_heads, head_dim]
    constant AttentionParams &p   [[buffer(6)]],
    uint h                        [[thread_position_in_grid]])
{
    if (h >= p.num_heads) return;

    uint kv_h = h / p.group_ratio;
    uint D = p.head_dim;
    uint T = p.page_tokens;

    float max_s = -1e30;
    float scores[64];
    if (T > 64) T = 64;

    for (uint t = 0; t < T; t++) {
        float dot = 0.0;
        for (uint d = 0; d < D; d++) {
            dot += Q[h * D + d] * K_page[(kv_h * T + t) * D + d];
        }
        float s = dot * p.scale;
        scores[t] = s;
        if (s > max_s) max_s = s;
    }

    float sum_exp = 0.0;
    for (uint t = 0; t < T; t++) {
        scores[t] = exp(scores[t] - max_s);
        sum_exp += scores[t];
    }

    for (uint d = 0; d < D; d++) {
        float acc = 0.0;
        for (uint t = 0; t < T; t++) {
            acc += scores[t] * V_page[(kv_h * T + t) * D + d];
        }
        out_o[h * D + d] = acc;
    }

    out_m[h] = max_s;
    out_l[h] = sum_exp;
}

// 2. Optimized Fused Multi-Page Decode Kernel (M12)
// Dispatches a single grid across all pages with vectorized float4 SIMD register access
kernel void paged_attention_fused_decode(
    device const float *Q             [[buffer(0)]], // [num_heads, head_dim]
    device const float *K_pages       [[buffer(1)]], // Packed [total_pages, num_kv_heads, 16, head_dim]
    device const float *V_pages       [[buffer(2)]], // Packed [total_pages, num_kv_heads, 16, head_dim]
    device const uint *page_lengths   [[buffer(3)]], // [total_pages]
    device float *out_o               [[buffer(4)]], // [num_heads, head_dim]
    constant FusedAttentionParams &p  [[buffer(5)]],
    uint h                            [[thread_position_in_grid]])
{
    if (h >= p.num_heads) return;

    uint kv_h = h / p.group_ratio;
    uint D = p.head_dim;
    uint D4 = D / 4; // 64 / 4 = 16 float4 vectors
    uint block_size = 16;

    device const float4 *Q4 = reinterpret_cast<device const float4*>(Q + h * D);

    float running_m = -1e30;
    float running_l = 0.0;
    float4 running_acc4[16];
    for (uint i = 0; i < 16; i++) running_acc4[i] = float4(0.0f);

    for (uint pg = 0; pg < p.total_pages; pg++) {
        uint T = page_lengths[pg];
        if (T == 0) continue;
        if (T > block_size) T = block_size;

        uint base_offset4 = (pg * (p.num_kv_heads * block_size * D) + kv_h * (block_size * D)) / 4;
        device const float4 *K_base4 = reinterpret_cast<device const float4*>(K_pages) + base_offset4;
        device const float4 *V_base4 = reinterpret_cast<device const float4*>(V_pages) + base_offset4;

        // Vectorized dot products with float4
        float page_max = -1e30;
        float scores[16];
        for (uint t = 0; t < T; t++) {
            float4 dot4 = float4(0.0f);
            uint k_row = t * D4;
            #pragma unroll
            for (uint i = 0; i < 16; i++) {
                dot4 += Q4[i] * K_base4[k_row + i];
            }
            float dot = dot4.x + dot4.y + dot4.z + dot4.w;
            float s = dot * p.scale;
            scores[t] = s;
            if (s > page_max) page_max = s;
        }

        // Softmax weights & normalizer for this page
        float page_l = 0.0;
        for (uint t = 0; t < T; t++) {
            scores[t] = exp(scores[t] - page_max);
            page_l += scores[t];
        }

        // Vectorized Page output accumulator
        float4 page_out4[16];
        for (uint i = 0; i < 16; i++) page_out4[i] = float4(0.0f);
        for (uint t = 0; t < T; t++) {
            float s = scores[t];
            uint v_row = t * D4;
            #pragma unroll
            for (uint i = 0; i < 16; i++) {
                page_out4[i] += s * V_base4[v_row + i];
            }
        }

        // Online Softmax update across pages
        float new_m = max(running_m, page_max);
        float alpha = exp(running_m - new_m);
        float beta = exp(page_max - new_m);

        running_l = alpha * running_l + beta * page_l;
        for (uint i = 0; i < 16; i++) {
            running_acc4[i] = alpha * running_acc4[i] + beta * page_out4[i];
        }
        running_m = new_m;
    }

    // Final normalization
    float norm = running_l != 0.0 ? running_l : 1.0;
    device float4 *out_o4 = reinterpret_cast<device float4*>(out_o + h * D);
    for (uint i = 0; i < 16; i++) {
        out_o4[i] = running_acc4[i] / norm;
    }
}

// 3. SIMD-Group Matrix matmul microbenchmark kernel
kernel void test_sg_matmul(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C      [[buffer(2)]],
    constant uint3 &dims [[buffer(3)]],
    uint2 tg_pos         [[threadgroup_position_in_grid]],
    uint simd_lane_id    [[thread_index_in_simdgroup]])
{
    uint M = dims.x;
    uint N = dims.y;
    uint K = dims.z;

    uint row = tg_pos.y * 8;
    uint col = tg_pos.x * 8;
    if (row >= M || col >= N) return;

    simdgroup_matrix<float, 8, 8> c_mat = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < K; k += 8) {
        simdgroup_matrix<half, 8, 8> a_mat;
        simdgroup_matrix<half, 8, 8> b_mat;
        simdgroup_load(a_mat, A + row * K + k, K);
        simdgroup_load(b_mat, B + k * N + col, N);
        simdgroup_multiply_accumulate(c_mat, a_mat, b_mat, c_mat);
    }

    simdgroup_store(c_mat, C + row * N + col, N);
}

// 4. M13 SIMD-Group Cooperative Paged Prefill Attention Kernel
struct PrefillPagedAttentionParams {
    uint num_heads;     // 9
    uint num_kv_heads;  // 3
    uint head_dim;      // 64
    uint chunk_len;     // C
    uint total_pages;   // number of resident pages
    uint past_tokens;   // total past tokens in previous pages
    uint group_ratio;   // 3
    float scale;        // 1.0 / 8.0
};

kernel void prefill_paged_attention_pages(
    device const float *Q             [[buffer(0)]], // [num_heads, chunk_len, 64]
    device const float *K_pages       [[buffer(1)]], // Packed [total_pages, num_kv_heads, 16, 64]
    device const float *V_pages       [[buffer(2)]], // Packed [total_pages, num_kv_heads, 16, 64]
    device const uint *page_lengths   [[buffer(3)]], // [total_pages]
    device float *Out                 [[buffer(4)]], // [num_heads, chunk_len, 64]
    constant PrefillPagedAttentionParams &p [[buffer(5)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint lid                          [[thread_index_in_threadgroup]])
{
    uint q_idx = tg_pos.x;
    uint h = tg_pos.y;
    if (q_idx >= p.chunk_len || h >= p.num_heads) return;

    uint kv_h = h / p.group_ratio;
    uint D = p.head_dim;
    uint max_attend_k = p.past_tokens + q_idx;

    threadgroup float smem_q[64];
    smem_q[lid] = Q[(h * p.chunk_len + q_idx) * D + lid];
    smem_q[lid + 32] = Q[(h * p.chunk_len + q_idx) * D + lid + 32];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float running_m = -1e30;
    float running_l = 0.0;
    float my_out_0 = 0.0f;
    float my_out_1 = 0.0f;

    uint current_token_offset = 0;

    for (uint pg = 0; pg < p.total_pages; pg++) {
        uint T = page_lengths[pg];
        if (T == 0) continue;
        if (current_token_offset > max_attend_k) break;

        uint base_offset = pg * (p.num_kv_heads * 16 * D) + kv_h * (16 * D);
        device const float *K_base = K_pages + base_offset;
        device const float *V_base = V_pages + base_offset;

        float score = -1e30;
        uint k_pos_in_page = lid;
        uint abs_k_pos = current_token_offset + k_pos_in_page;

        if (k_pos_in_page < T && abs_k_pos <= max_attend_k) {
            device const float *k_vec = K_base + k_pos_in_page * D;
            float dot = 0.0f;
            for (uint d = 0; d < 64; d++) {
                dot += smem_q[d] * k_vec[d];
            }
            score = dot * p.scale;
        }

        float tile_max = simd_max(score);
        float p_val = (k_pos_in_page < T && abs_k_pos <= max_attend_k) ? exp(score - tile_max) : 0.0f;
        float tile_l = simd_sum(p_val);

        float d0_sum = 0.0f;
        float d1_sum = 0.0f;
        for (uint i = 0; i < min(T, 16u); i++) {
            if (current_token_offset + i <= max_attend_k) {
                float w = simd_broadcast(p_val, i);
                d0_sum += w * V_base[i * D + lid];
                d1_sum += w * V_base[i * D + lid + 32];
            }
        }

        float new_m = max(running_m, tile_max);
        float alpha = exp(running_m - new_m);
        float beta = exp(tile_max - new_m);

        running_l = alpha * running_l + beta * tile_l;
        my_out_0 = alpha * my_out_0 + beta * d0_sum;
        my_out_1 = alpha * my_out_1 + beta * d1_sum;
        running_m = new_m;

        current_token_offset += T;
    }

    float norm = running_l > 0.0f ? running_l : 1.0f;
    Out[(h * p.chunk_len + q_idx) * D + lid] = my_out_0 / norm;
    Out[(h * p.chunk_len + q_idx) * D + lid + 32] = my_out_1 / norm;
}
"""


# ---------------------------------------------------------------------------
# Metal Execution Backend
# ---------------------------------------------------------------------------

class MetalExecutionBackend:
    """Native Metal execution and command scheduling backend coexisting with MLX."""

    def __init__(self, attention_variant: str = "fused", prefill_variant: str = "mlx_reference") -> None:
        import mlx.core as mx
        self._mx = mx
        self.device = MetalDevice()
        self.scheduler = MetalCommandScheduler(self.device)
        self.compiled_library = self.device.compile_library(PAGED_ATTN_SHADER_SOURCE)
        self.pso_paged_attn = self.device.new_compute_pipeline_state(
            self.compiled_library, "paged_attention_page_step"
        )
        self.pso_fused_attn = self.device.new_compute_pipeline_state(
            self.compiled_library, "paged_attention_fused_decode"
        )
        self.pso_prefill_paged_attn = self.device.new_compute_pipeline_state(
            self.compiled_library, "prefill_paged_attention_pages"
        )
        self.attention_variant = attention_variant  # 'baseline' or 'fused'
        self.prefill_variant = prefill_variant      # 'mlx_reference' or 'metal_tiled'
        self.device_name = self.device.device_name
        self.backend_name = f"Native Metal ({self.device.device_name})"
        self.op_count: int = 0
        self.transfer_count: int = 0
        self.total_bytes_transferred: int = 0
        self.cpu_fallback_count: int = 0

        # M13: Compiled fused MLP operator (SwiGLU)
        def _fused_mlp_fn(x, gw, uw, dw):
            g = mx.matmul(x, gw.T)
            u = mx.matmul(x, uw.T)
            sg = mx.sigmoid(g) * g
            h = sg * u
            return mx.matmul(h, dw.T)
        self._compiled_mlp = mx.compile(_fused_mlp_fn)

        # M14: Compiled fused RMSNorm + QKV operator
        def _fused_rmsnorm_qkv_fn(x, gamma, w_qkv, eps=1e-5):
            mean_sq = mx.mean(mx.square(x), axis=-1, keepdims=True)
            normed = x * mx.rsqrt(mean_sq + eps) * gamma
            return mx.matmul(normed, w_qkv.T)
        self._compiled_rmsnorm_qkv = mx.compile(_fused_rmsnorm_qkv_fn)

    def paged_attention_step(
        self,
        q_arr: Any,  # [num_heads, 1, head_dim] or [1, num_heads, 1, head_dim]
        pages: list[Any],
        scale: float | None = None,
    ) -> Any:
        """Execute single-token decode attention using either baseline or optimized fused kernel."""
        if self.attention_variant == "fused":
            return self._paged_attention_fused(q_arr, pages, scale=scale)
        return self._paged_attention_baseline(q_arr, pages, scale=scale)

    def _paged_attention_fused(
        self,
        q_arr: Any,
        pages: list[Any],
        scale: float | None = None,
    ) -> Any:
        """Execute single-token decode attention across all pages in a single fused GPU dispatch."""
        import mlx.core as mx

        if q_arr.ndim == 4:
            q_3d = q_arr.squeeze(0)  # [num_heads, 1, head_dim]
        else:
            q_3d = q_arr

        num_heads = q_3d.shape[0]
        head_dim = q_3d.shape[2]
        num_kv_heads = pages[0].num_kv_heads
        group_ratio = num_heads // num_kv_heads
        total_pages = len(pages)
        if scale is None:
            scale = 1.0 / math.sqrt(head_dim)

        orig_dtype = q_arr.dtype

        # 1. Prepare Query float32 buffer
        mx.eval(q_3d)
        q_f32 = q_3d.squeeze(1).astype(mx.float32)
        mx.eval(q_f32)
        buf_q = self.device.new_buffer_with_bytes(bytes(memoryview(q_f32)))

        # 2. Pack all K and V pages into contiguous packed arrays (padded to 16 tokens)
        k_list = []
        v_list = []
        lens_list = []
        for p in pages:
            if p.k_device is None or p.v_device is None:
                raise DeviceMemoryError(f"Page {p.block_id} is missing device tensors during Metal attention")
            k_f = p.k_device.astype(mx.float32)
            v_f = p.v_device.astype(mx.float32)
            curr_tokens = p.token_count
            lens_list.append(curr_tokens)
            k_slice = k_f[:, :curr_tokens, :]
            v_slice = v_f[:, :curr_tokens, :]
            if curr_tokens < 16:
                pad_w = 16 - curr_tokens
                k_pad = mx.pad(k_slice, [(0, 0), (0, pad_w), (0, 0)])
                v_pad = mx.pad(v_slice, [(0, 0), (0, pad_w), (0, 0)])
                k_list.append(k_pad)
                v_list.append(v_pad)
            else:
                k_list.append(k_slice[:, :16, :])
                v_list.append(v_slice[:, :16, :])

        k_packed = mx.stack(k_list, axis=0)  # [total_pages, num_kv_heads, 16, head_dim]
        v_packed = mx.stack(v_list, axis=0)
        mx.eval(k_packed, v_packed)

        buf_k = self.device.new_buffer_with_bytes(bytes(memoryview(k_packed)))
        buf_v = self.device.new_buffer_with_bytes(bytes(memoryview(v_packed)))
        buf_lens = self.device.new_buffer_with_bytes(struct.pack(f"{total_pages}I", *lens_list))
        buf_out = self.device.new_buffer_with_length(num_heads * head_dim * 4)

        # 3. Parameters struct
        params_bytes = struct.pack("5If", num_heads, num_kv_heads, head_dim, group_ratio, total_pages, scale)
        buf_p = self.device.new_buffer_with_bytes(params_bytes)

        # 4. Single command buffer submission
        buf_id, cmd_buf = self.scheduler.create_command_buffer()
        sel = self.device._sel
        encoder = self.device._msg_ptr(cmd_buf, sel("computeCommandEncoder"))

        msg_set_pso = ctypes.cast(
            self.device._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        )
        msg_set_pso(encoder, sel("setComputePipelineState:"), self.pso_fused_attn)

        msg_set_buf = ctypes.cast(
            self.device._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
        )
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_q, 0, 0)
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_k, 0, 1)
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_v, 0, 2)
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_lens, 0, 3)
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_out, 0, 4)
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_p, 0, 5)

        grid_size = MTLSize(num_heads, 1, 1)
        tg_size = MTLSize(min(num_heads, 32), 1, 1)
        msg_dispatch = ctypes.cast(
            self.device._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, MTLSize, MTLSize)
        )
        msg_dispatch(encoder, sel("dispatchThreads:threadsPerThreadgroup:"), grid_size, tg_size)
        self.device._msg_void(encoder, sel("endEncoding"))

        self.scheduler.submit_and_wait(buf_id, cmd_buf)
        self.op_count += 1

        out_raw = self.device.buffer_contents(buf_out, num_heads * head_dim * 4)
        fin_flat = list(struct.unpack(f"{num_heads * head_dim}f", out_raw))
        arr_f32 = mx.array(fin_flat, dtype=mx.float32).reshape(1, num_heads, 1, head_dim)
        res = arr_f32.astype(orig_dtype)
        mx.eval(res)
        return res

    def _paged_attention_baseline(
        self,
        q_arr: Any,
        pages: list[Any],
        scale: float | None = None,
    ) -> Any:
        """Baseline M11 paged attention executing one dispatch per page."""
        import mlx.core as mx

        if q_arr.ndim == 4:
            q_3d = q_arr.squeeze(0)
        else:
            q_3d = q_arr

        num_heads = q_3d.shape[0]
        head_dim = q_3d.shape[2]
        num_kv_heads = pages[0].num_kv_heads
        group_ratio = num_heads // num_kv_heads
        if scale is None:
            scale = 1.0 / math.sqrt(head_dim)

        orig_dtype = q_arr.dtype

        mx.eval(q_3d)
        q_f32 = q_3d.squeeze(1).astype(mx.float32)
        mx.eval(q_f32)
        q_bytes = bytes(memoryview(q_f32))
        buf_q = self.device.new_buffer_with_bytes(q_bytes)

        buf_m = self.device.new_buffer_with_length(num_heads * 4)
        buf_l = self.device.new_buffer_with_length(num_heads * 4)
        buf_o = self.device.new_buffer_with_length(num_heads * head_dim * 4)

        running_m: list[float] | None = None
        running_l: list[float] | None = None
        running_out: list[list[float]] | None = None

        sel = self.device._sel

        for p in pages:
            if p.k_device is None or p.v_device is None:
                raise DeviceMemoryError(f"Page {p.block_id} is missing device tensors during Metal attention")

            b_len = p.token_count
            k_dev = p.k_device.astype(mx.float32)
            v_dev = p.v_device.astype(mx.float32)
            mx.eval(k_dev, v_dev)

            k_bytes = bytes(memoryview(k_dev))
            v_bytes = bytes(memoryview(v_dev))
            buf_k = self.device.new_buffer_with_bytes(k_bytes)
            buf_v = self.device.new_buffer_with_bytes(v_bytes)

            params_bytes = struct.pack("5If", num_heads, num_kv_heads, head_dim, group_ratio, b_len, scale)
            buf_p = self.device.new_buffer_with_bytes(params_bytes)

            buf_id, cmd_buf = self.scheduler.create_command_buffer()
            encoder = self.device._msg_ptr(cmd_buf, sel("computeCommandEncoder"))

            msg_set_pso = ctypes.cast(
                self.device._libobjc.objc_msgSend,
                ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
            )
            msg_set_pso(encoder, sel("setComputePipelineState:"), self.pso_paged_attn)

            msg_set_buf = ctypes.cast(
                self.device._libobjc.objc_msgSend,
                ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
            )
            msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_q, 0, 0)
            msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_k, 0, 1)
            msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_v, 0, 2)
            msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_m, 0, 3)
            msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_l, 0, 4)
            msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_o, 0, 5)
            msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_p, 0, 6)

            grid_size = MTLSize(num_heads, 1, 1)
            tg_size = MTLSize(min(num_heads, 32), 1, 1)
            msg_dispatch = ctypes.cast(
                self.device._libobjc.objc_msgSend,
                ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, MTLSize, MTLSize)
            )
            msg_dispatch(encoder, sel("dispatchThreads:threadsPerThreadgroup:"), grid_size, tg_size)
            self.device._msg_void(encoder, sel("endEncoding"))

            self.scheduler.submit_and_wait(buf_id, cmd_buf)
            self.op_count += 1

            m_raw = self.device.buffer_contents(buf_m, num_heads * 4)
            l_raw = self.device.buffer_contents(buf_l, num_heads * 4)
            o_raw = self.device.buffer_contents(buf_o, num_heads * head_dim * 4)

            m_j = list(struct.unpack(f"{num_heads}f", m_raw))
            l_j = list(struct.unpack(f"{num_heads}f", l_raw))
            o_flat = list(struct.unpack(f"{num_heads * head_dim}f", o_raw))
            out_j = [o_flat[h * head_dim : (h + 1) * head_dim] for h in range(num_heads)]

            if running_m is None:
                running_m = m_j
                running_l = l_j
                running_out = out_j
            else:
                for h in range(num_heads):
                    new_m = max(running_m[h], m_j[h])
                    alpha = math.exp(running_m[h] - new_m)
                    beta = math.exp(m_j[h] - new_m)
                    running_l[h] = alpha * running_l[h] + beta * l_j[h]
                    for d in range(head_dim):
                        running_out[h][d] = alpha * running_out[h][d] + beta * out_j[h][d]
                    running_m[h] = new_m

        assert running_out is not None and running_l is not None
        fin_flat = []
        for h in range(num_heads):
            norm = running_l[h] if running_l[h] != 0 else 1.0
            fin_flat.extend([val / norm for val in running_out[h]])

        arr_f32 = mx.array(fin_flat, dtype=mx.float32).reshape(1, num_heads, 1, head_dim)
        res = arr_f32.astype(orig_dtype)
        mx.eval(res)
        return res

    def prefill_paged_attention(
        self,
        q_arr: Any,
        pages: list[Any],
        scale: float | None = None,
    ) -> Any:
        """Execute chunked causal attention over paged KV memory using tiled SIMD-cooperative Metal kernel.

        Parameters
        ----------
        q_arr : mx.array
            Query tensor [1, num_heads, chunk_len, head_dim] or [num_heads, chunk_len, head_dim].
        pages : list[KVBlock]
            Resident KV pages.
        scale : float | None
            Scale factor (default 1 / sqrt(head_dim)).
        """
        import mlx.core as mx

        if q_arr.ndim == 4:
            q_3d = q_arr.squeeze(0)  # [num_heads, chunk_len, head_dim]
        else:
            q_3d = q_arr

        num_heads = q_3d.shape[0]
        chunk_len = q_3d.shape[1]
        head_dim = q_3d.shape[2]
        num_kv_heads = pages[0].num_kv_heads
        group_ratio = num_heads // num_kv_heads
        total_pages = len(pages)
        if scale is None:
            scale = 1.0 / math.sqrt(head_dim)

        total_kv = sum(p.token_count for p in pages)
        past_tokens = max(0, total_kv - chunk_len)
        orig_dtype = q_arr.dtype

        # 1. Query buffer (float32)
        mx.eval(q_3d)
        q_f32 = q_3d.astype(mx.float32)
        mx.eval(q_f32)
        buf_q = self.device.new_buffer_with_bytes(bytes(memoryview(q_f32)))

        # 2. Pack K and V pages
        k_list = []
        v_list = []
        lens_list = []
        for p in pages:
            if p.k_device is None or p.v_device is None:
                raise DeviceMemoryError(f"Page {p.block_id} is missing device tensors during Metal prefill attention")
            k_f = p.k_device.astype(mx.float32)
            v_f = p.v_device.astype(mx.float32)
            curr_tokens = p.token_count
            lens_list.append(curr_tokens)
            k_slice = k_f[:, :curr_tokens, :]
            v_slice = v_f[:, :curr_tokens, :]
            if curr_tokens < 16:
                pad_w = 16 - curr_tokens
                k_pad = mx.pad(k_slice, [(0, 0), (0, pad_w), (0, 0)])
                v_pad = mx.pad(v_slice, [(0, 0), (0, pad_w), (0, 0)])
                k_list.append(k_pad)
                v_list.append(v_pad)
            else:
                k_list.append(k_slice[:, :16, :])
                v_list.append(v_slice[:, :16, :])

        k_packed = mx.stack(k_list, axis=0)  # [total_pages, num_kv_heads, 16, head_dim]
        v_packed = mx.stack(v_list, axis=0)
        mx.eval(k_packed, v_packed)

        buf_k = self.device.new_buffer_with_bytes(bytes(memoryview(k_packed)))
        buf_v = self.device.new_buffer_with_bytes(bytes(memoryview(v_packed)))
        buf_lens = self.device.new_buffer_with_bytes(struct.pack(f"{total_pages}I", *lens_list))
        buf_out = self.device.new_buffer_with_length(num_heads * chunk_len * head_dim * 4)

        # 3. Parameters struct
        params_bytes = struct.pack(
            "7If",
            num_heads,
            num_kv_heads,
            head_dim,
            chunk_len,
            total_pages,
            past_tokens,
            group_ratio,
            scale,
        )
        buf_p = self.device.new_buffer_with_bytes(params_bytes)

        # 4. Command buffer dispatch
        buf_id, cmd_buf = self.scheduler.create_command_buffer()
        sel = self.device._sel
        encoder = self.device._msg_ptr(cmd_buf, sel("computeCommandEncoder"))

        msg_set_pso = ctypes.cast(
            self.device._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p),
        )
        msg_set_pso(encoder, sel("setComputePipelineState:"), self.pso_prefill_paged_attn)

        msg_set_buf = ctypes.cast(
            self.device._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t),
        )
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_q, 0, 0)
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_k, 0, 1)
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_v, 0, 2)
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_lens, 0, 3)
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_out, 0, 4)
        msg_set_buf(encoder, sel("setBuffer:offset:atIndex:"), buf_p, 0, 5)

        # Grid: (chunk_len, num_heads, 1) threadgroups of 32 threads (1 SIMD group)
        grid_size = MTLSize(chunk_len, num_heads, 1)
        tg_size = MTLSize(32, 1, 1)
        msg_dispatch = ctypes.cast(
            self.device._libobjc.objc_msgSend,
            ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, MTLSize, MTLSize),
        )
        msg_dispatch(encoder, sel("dispatchThreadgroups:threadsPerThreadgroup:"), grid_size, tg_size)
        self.device._msg_void(encoder, sel("endEncoding"))

        self.scheduler.submit_and_wait(buf_id, cmd_buf)
        self.op_count += 1

        out_raw = self.device.buffer_contents(buf_out, num_heads * chunk_len * head_dim * 4)
        fin_flat = list(struct.unpack(f"{num_heads * chunk_len * head_dim}f", out_raw))
        arr_f32 = mx.array(fin_flat, dtype=mx.float32).reshape(1, num_heads, chunk_len, head_dim)
        res = arr_f32.astype(orig_dtype)
        mx.eval(res)
        return res

    def transfer_to_device(self, tensor_name: str, host_data: bytes) -> DeviceBuffer:
        """Create a device-resident buffer using shared unified memory."""
        try:
            arr = self._mx.array(host_data)
            self._mx.eval(arr)
            size = len(host_data)
            self.transfer_count += 1
            self.total_bytes_transferred += size

            return DeviceBuffer(
                tensor_name=tensor_name,
                size_bytes=size,
                data=arr,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=arr,
            )
        except Exception:
            buf = self.device.new_buffer_with_bytes(host_data)
            size = len(host_data)
            self.transfer_count += 1
            self.total_bytes_transferred += size
            return DeviceBuffer(
                tensor_name=tensor_name,
                size_bytes=size,
                data=host_data,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=buf,
            )

    def transfer_to_host(self, buffer: DeviceBuffer) -> bytes:
        if isinstance(buffer.device_handle, self._mx.array):
            self._mx.eval(buffer.device_handle)
            return bytes(memoryview(buffer.device_handle))
        elif isinstance(buffer.device_handle, ctypes.c_void_p):
            return self.device.buffer_contents(buffer.device_handle, buffer.size_bytes)
        return bytes(buffer.data) if buffer.data else b""

    def execute_operation(
        self,
        op_name: str,
        inputs: list[DeviceBuffer],
        **kwargs: Any,
    ) -> DeviceBuffer:
        """Execute operation with MLX operations, incrementing op_count."""
        mx = self._mx
        self.op_count += 1
        if op_name == "rmsnorm":
            x = inputs[0].device_handle
            weight = inputs[1].device_handle
            eps = float(kwargs.get("eps", 1e-5))
            mean_sq = mx.mean(mx.square(x), axis=-1, keepdims=True)
            out = x * mx.rsqrt(mean_sq + eps) * weight
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", f"{inputs[0].tensor_name}_rmsnorm"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        elif op_name == "linear":
            x = inputs[0].device_handle
            weight = inputs[1].device_handle
            if len(weight.shape) == 2 and weight.shape[-1] != x.shape[-1] and weight.shape[0] == x.shape[-1]:
                out = mx.matmul(x, weight)
            elif len(weight.shape) == 2 and weight.shape[-1] == x.shape[-1]:
                out = mx.matmul(x, weight.T)
            else:
                out = mx.matmul(x, weight.T)
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", f"{inputs[0].tensor_name}_linear"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        elif op_name == "silu":
            x = inputs[0].device_handle
            out = x * mx.sigmoid(x)
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", f"{inputs[0].tensor_name}_silu"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        elif op_name == "matmul":
            a = inputs[0].device_handle
            b = inputs[1].device_handle
            out = mx.matmul(a, b)
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", f"{inputs[0].tensor_name}_matmul_{inputs[1].tensor_name}"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        elif op_name == "vector_add":
            a = inputs[0].device_handle
            b = inputs[1].device_handle
            out = a + b
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", f"{inputs[0].tensor_name}_add_{inputs[1].tensor_name}"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        elif op_name == "elementwise_mul":
            a = inputs[0].device_handle
            b = inputs[1].device_handle
            out = a * b
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", f"{inputs[0].tensor_name}_mul_{inputs[1].tensor_name}"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        elif op_name == "rope":
            x = inputs[0].device_handle
            theta = float(kwargs.get("theta", 10000.0))
            offset = int(kwargs.get("offset", 0))
            traditional = bool(kwargs.get("traditional", True))
            S, H, D = x.shape
            x_trans = x.transpose(1, 0, 2)
            out = mx.fast.rope(
                x_trans, D, traditional=traditional, base=theta, scale=1.0, offset=offset
            ).transpose(1, 0, 2)
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", f"{inputs[0].tensor_name}_rope"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        elif op_name == "softmax":
            x = inputs[0].device_handle
            axis = int(kwargs.get("axis", -1))
            out = mx.softmax(x, axis=axis)
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", f"{inputs[0].tensor_name}_softmax"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        elif op_name == "attention_core":
            q = inputs[0].device_handle
            k = inputs[1].device_handle
            v = inputs[2].device_handle
            S, H_q, D = q.shape
            S_kv, H_kv, _ = k.shape
            q_t = q.transpose(1, 0, 2)[None, ...]
            k_t = k.transpose(1, 0, 2)[None, ...]
            v_t = v.transpose(1, 0, 2)[None, ...]
            scale = 1.0 / math.sqrt(D)
            mask = "causal" if (S == S_kv and S > 1) else None
            out_attn = mx.fast.scaled_dot_product_attention(
                q_t, k_t, v_t, scale=scale, mask=mask
            )
            out = out_attn.squeeze(0).transpose(1, 0, 2).reshape(S, H_q * D)
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", "attention_context"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        elif op_name in ("fused_mlp", "fused_swiglu"):
            # inputs: [x, gate_w, up_w, down_w]
            x = inputs[0].device_handle
            gw = inputs[1].device_handle
            uw = inputs[2].device_handle
            dw = inputs[3].device_handle
            out = self._compiled_mlp(x, gw, uw, dw)
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", f"{inputs[0].tensor_name}_fused_mlp"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        elif op_name == "fused_rmsnorm_qkv":
            # inputs: [x, gamma, w_qkv], kwargs: eps (float)
            x = inputs[0].device_handle
            gamma = inputs[1].device_handle
            w_qkv = inputs[2].device_handle
            eps = float(kwargs.get("eps", 1e-5))
            out = self._compiled_rmsnorm_qkv(x, gamma, w_qkv, eps)
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", f"{inputs[0].tensor_name}_fused_rmsnorm_qkv"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        elif op_name == "packed_qkv":
            # inputs: [normed_x, w_qkv]
            x = inputs[0].device_handle
            w_qkv = inputs[1].device_handle
            out = mx.matmul(x, w_qkv.T)
            mx.eval(out)
            return DeviceBuffer(
                tensor_name=kwargs.get("output_name", f"{inputs[0].tensor_name}_packed_qkv"),
                size_bytes=out.nbytes,
                data=out,
                is_resident=True,
                last_used_step=time.monotonic(),
                device_handle=out,
            )
        raise NotImplementedError(f"Metal backend does not directly execute op '{op_name}'")

    def synchronize(self) -> None:
        """Synchronize accelerator operations."""
        if hasattr(self._mx, "synchronize"):
            self._mx.synchronize()
