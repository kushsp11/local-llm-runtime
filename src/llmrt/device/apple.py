"""Apple Silicon Real Device Backend Integration (M3C).

Provides real accelerator / unified memory allocation, host <-> device transfers,
synchronization, and minimal device compute operations on Apple Silicon using MLX.
"""
from __future__ import annotations

import logging
import math
import platform
import subprocess
import time
from typing import Any

from llmrt.device.buffer import DeviceBuffer, DeviceMemoryError

logger = logging.getLogger(__name__)


def is_apple_silicon_available() -> bool:
    """Check if the current runtime environment is running on Apple Silicon with MLX."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx.core as mx  # type: ignore[import-untyped]
        return True
    except (ImportError, Exception):
        return False


def get_apple_silicon_device_info() -> dict[str, Any]:
    """Retrieve verified platform and hardware details without guessing."""
    info: dict[str, Any] = {
        "platform": platform.system(),
        "os_version": platform.mac_ver()[0] or platform.version(),
        "architecture": platform.machine(),
        "backend": "Apple Silicon (MLX)",
        "available": False,
        "framework_version": "unknown",
        "default_device": "unknown",
        "metal_available": False,
        "unified_memory_bytes": None,
        "active_memory_bytes": None,
        "peak_memory_bytes": None,
    }

    # Query system unified RAM size via sysctl
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        info["unified_memory_bytes"] = int(out)
    except Exception:
        pass

    try:
        import mlx.core as mx
        info["available"] = True
        info["framework_version"] = getattr(mx, "__version__", "unknown")
        info["default_device"] = str(mx.default_device())

        if hasattr(mx, "metal"):
            info["metal_available"] = bool(mx.metal.is_available())

        # MLX active and peak memory tracking
        if hasattr(mx, "get_active_memory"):
            info["active_memory_bytes"] = mx.get_active_memory()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "get_active_memory"):
            info["active_memory_bytes"] = mx.metal.get_active_memory()

        if hasattr(mx, "get_peak_memory"):
            info["peak_memory_bytes"] = mx.get_peak_memory()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "get_peak_memory"):
            info["peak_memory_bytes"] = mx.metal.get_peak_memory()

    except ImportError:
        info["available"] = False
        info["error"] = "mlx not installed"

    return info


class AppleSiliconDeviceBackend:
    """Real Apple Silicon device backend using MLX for unified memory and GPU execution.

    Implements the DeviceBackend contract:
    - transfer_to_device(tensor_name, host_data) -> DeviceBuffer (device-backed MLX array)
    - transfer_to_host(buffer) -> bytes
    """

    def __init__(self) -> None:
        if not is_apple_silicon_available():
            raise DeviceMemoryError(
                "AppleSiliconDeviceBackend is not available on this platform. "
                "Requires Apple Silicon (arm64) on macOS with MLX installed."
            )
        import mlx.core as mx
        self._mx = mx
        self.transfer_count = 0
        self.total_bytes_transferred = 0
        self.cpu_fallback_count = 0

        def _fused_mlp_fn(x, gw, uw, dw):
            g = mx.matmul(x, gw.T)
            u = mx.matmul(x, uw.T)
            sg = mx.sigmoid(g) * g
            h = sg * u
            return mx.matmul(h, dw.T)

        self._compiled_mlp = mx.compile(_fused_mlp_fn)

        def _fused_rmsnorm_qkv_fn(x, gamma, w_qkv, eps=1e-5):
            mean_sq = mx.mean(mx.square(x), axis=-1, keepdims=True)
            normed = x * mx.rsqrt(mean_sq + eps) * gamma
            return mx.matmul(normed, w_qkv.T)

        self._compiled_rmsnorm_qkv = mx.compile(_fused_rmsnorm_qkv_fn)


    def transfer_to_device(self, tensor_name: str, host_data: bytes) -> DeviceBuffer:
        """Transfer host bytes into a real device-backed MLX array in unified memory.

        Calls mx.eval() to ensure synchronous evaluation and residency.
        """
        try:
            # Create MLX array from host bytes
            arr = self._mx.array(host_data)
            # Evaluate array to force device residency / memory realization
            self._mx.eval(arr)
            self._mx.synchronize()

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
        except Exception as e:
            logger.error("Apple Silicon transfer_to_device failed for '%s': %s", tensor_name, e)
            raise DeviceMemoryError(f"Apple Silicon transfer failed for '{tensor_name}': {e}") from e

    def transfer_to_host(self, buffer: DeviceBuffer) -> bytes:
        """Read back device-backed MLX array into host bytes."""
        try:
            arr = buffer.device_handle if buffer.device_handle is not None else buffer.data
            if isinstance(arr, self._mx.array):
                # Ensure evaluation before copying back to host memory
                self._mx.eval(arr)
                # Zero-copy buffer protocol readback
                return bytes(memoryview(arr))
            elif isinstance(arr, (bytes, bytearray)):
                return bytes(arr)
            else:
                return bytes(memoryview(arr))
        except Exception as e:
            logger.error("Apple Silicon transfer_to_host failed for '%s': %s", buffer.tensor_name, e)
            raise DeviceMemoryError(f"Apple Silicon readback failed for '{buffer.tensor_name}': {e}") from e

    def execute_operation(
        self,
        op_name: str,
        inputs: list[DeviceBuffer],
        **kwargs: Any,
    ) -> DeviceBuffer:
        """Execute a minimal real tensor operation on Apple Silicon via MLX.

        Supported operations:
        - "vector_add": Elementwise vector addition of two float32 or uint8 arrays
        - "matmul": 2D matrix multiplication of float32 tensors (M x K) @ (K x N)
        """
        mx = self._mx
        try:
            if op_name == "vector_add":
                if len(inputs) < 2:
                    raise ValueError("vector_add requires at least 2 input buffers")
                a = inputs[0].device_handle
                b = inputs[1].device_handle
                out = a + b
                mx.eval(out)
                out_name = kwargs.get("output_name", f"{inputs[0].tensor_name}_add_{inputs[1].tensor_name}")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            elif op_name == "matmul":
                if len(inputs) < 2:
                    raise ValueError("matmul requires 2 input buffers")
                a = inputs[0].device_handle
                b = inputs[1].device_handle
                out = mx.matmul(a, b)
                mx.eval(out)
                out_name = kwargs.get("output_name", f"{inputs[0].tensor_name}_matmul_{inputs[1].tensor_name}")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            elif op_name == "rmsnorm":
                # inputs: [x_buffer, weight_buffer], kwargs: eps (float)
                if len(inputs) < 2:
                    raise ValueError("rmsnorm requires 2 input buffers: [x, weight]")
                x = inputs[0].device_handle
                weight = inputs[1].device_handle
                eps = float(kwargs.get("eps", 1e-5))
                out = mx.fast.rms_norm(x, weight, eps)
                mx.eval(out)
                out_name = kwargs.get("output_name", f"{inputs[0].tensor_name}_rmsnorm")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            elif op_name == "linear":
                # inputs: [x_buffer, weight_buffer]
                # In LLaMA/PyTorch, linear layer has weight shape [out_features, in_features]
                # and computes x @ weight.T
                if len(inputs) < 2:
                    raise ValueError("linear requires 2 input buffers: [x, weight]")
                x = inputs[0].device_handle
                weight_buf = inputs[1]
                qw = getattr(weight_buf, "quant_weight", None)
                if qw is None and hasattr(weight_buf.device_handle, "scales"):
                    qw = weight_buf.device_handle

                if qw is not None:
                    w = qw.weight
                    if hasattr(w, "dtype") and w.dtype == mx.uint8:
                        w = w.view(mx.uint32)
                        mx.eval(w)
                    scales = qw.scales
                    biases = qw.biases
                    if biases is not None and scales is not None and hasattr(biases, "shape") and hasattr(scales, "shape"):
                        if biases.shape != scales.shape:
                            if biases.ndim == 1 and biases.shape[0] == scales.shape[0]:
                                biases = mx.broadcast_to(biases[:, None], scales.shape)
                            else:
                                biases = None
                    out = mx.quantized_matmul(
                        x,
                        w,
                        scales=scales,
                        biases=biases,
                        transpose=True,
                        group_size=qw.group_size,
                        bits=qw.bits,
                    )
                else:
                    weight = weight_buf.device_handle
                    if len(weight.shape) == 2 and weight.shape[-1] != x.shape[-1] and weight.shape[0] == x.shape[-1]:
                        out = mx.matmul(x, weight)
                    elif len(weight.shape) == 2 and weight.shape[-1] == x.shape[-1]:
                        out = mx.matmul(x, weight.T)
                    else:
                        out = mx.matmul(x, weight.T)
                mx.eval(out)
                out_name = kwargs.get("output_name", f"{inputs[0].tensor_name}_linear")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            elif op_name == "silu":
                if len(inputs) < 1:
                    raise ValueError("silu requires at least 1 input buffer")
                x = inputs[0].device_handle
                out = x * mx.sigmoid(x)
                mx.eval(out)
                out_name = kwargs.get("output_name", f"{inputs[0].tensor_name}_silu")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            elif op_name == "elementwise_mul":
                if len(inputs) < 2:
                    raise ValueError("elementwise_mul requires at least 2 input buffers")
                a = inputs[0].device_handle
                b = inputs[1].device_handle
                out = a * b
                mx.eval(out)
                out_name = kwargs.get("output_name", f"{inputs[0].tensor_name}_mul_{inputs[1].tensor_name}")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            elif op_name == "rope":
                # inputs: [x_buffer], kwargs: theta (float, default 10000.0), offset (int, default 0), traditional (bool, default True)
                if len(inputs) < 1:
                    raise ValueError("rope requires at least 1 input buffer [x]")
                x = inputs[0].device_handle
                theta = float(kwargs.get("theta", 10000.0))
                offset = int(kwargs.get("offset", 0))
                traditional = bool(kwargs.get("traditional", True))
                S, H, D = x.shape
                # mx.fast.rope expects input shape (..., T, D). For [S, H, D], transpose to [H, S, D]
                x_trans = x.transpose(1, 0, 2)
                out = mx.fast.rope(
                    x_trans, D, traditional=traditional, base=theta, scale=1.0, offset=offset
                ).transpose(1, 0, 2)
                mx.eval(out)
                out_name = kwargs.get("output_name", f"{inputs[0].tensor_name}_rope")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            elif op_name == "softmax":
                if len(inputs) < 1:
                    raise ValueError("softmax requires at least 1 input buffer [x]")
                x = inputs[0].device_handle
                axis = int(kwargs.get("axis", -1))
                out = mx.softmax(x, axis=axis)
                mx.eval(out)
                out_name = kwargs.get("output_name", f"{inputs[0].tensor_name}_softmax")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            elif op_name == "attention_core":
                # inputs: [q_rot_buffer, k_rot_buffer, v_buffer]
                # q_rot: [seq_len, num_q_heads, head_dim]
                # k_rot: [seq_len_kv, num_kv_heads, head_dim]
                # v: [seq_len_kv, num_kv_heads, head_dim]
                if len(inputs) < 3:
                    raise ValueError("attention_core requires 3 input buffers: [q_rot, k_rot, v]")
                q = inputs[0].device_handle
                k = inputs[1].device_handle
                v = inputs[2].device_handle
                S, H_q, D = q.shape
                S_kv, H_kv, _ = k.shape
                # Transpose to [1, H, S, D]
                q_t = q.transpose(1, 0, 2)[None, ...]
                k_t = k.transpose(1, 0, 2)[None, ...]
                v_t = v.transpose(1, 0, 2)[None, ...]
                scale = 1.0 / math.sqrt(D)
                if S == S_kv and S > 1:
                    mask = "causal"
                else:
                    mask = None
                out_attn = mx.fast.scaled_dot_product_attention(
                    q_t, k_t, v_t, scale=scale, mask=mask
                )
                out = out_attn.squeeze(0).transpose(1, 0, 2).reshape(S, H_q * D)
                mx.eval(out)
                out_name = kwargs.get("output_name", "attention_context")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            elif op_name in ("fused_mlp", "fused_swiglu"):
                x = inputs[0].device_handle
                if (
                    getattr(inputs[1], "quant_weight", None) is not None
                    or hasattr(inputs[1].device_handle, "scales")
                    or getattr(inputs[2], "quant_weight", None) is not None
                    or getattr(inputs[3], "quant_weight", None) is not None
                ):
                    raise NotImplementedError("fused_mlp does not support quantized weights")
                gw = inputs[1].device_handle
                uw = inputs[2].device_handle
                dw = inputs[3].device_handle
                out = self._compiled_mlp(x, gw, uw, dw)
                mx.eval(out)
                out_name = kwargs.get("output_name", f"{inputs[0].tensor_name}_fused_mlp")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            elif op_name == "fused_rmsnorm_qkv":
                # inputs: [x, gamma, w_qkv], kwargs: eps (float)
                if len(inputs) < 3:
                    raise ValueError("fused_rmsnorm_qkv requires 3 inputs: [x, gamma, w_qkv]")
                x = inputs[0].device_handle
                gamma = inputs[1].device_handle
                w_qkv = inputs[2].device_handle
                eps = float(kwargs.get("eps", 1e-5))
                out = self._compiled_rmsnorm_qkv(x, gamma, w_qkv, eps)
                mx.eval(out)
                out_name = kwargs.get("output_name", f"{inputs[0].tensor_name}_fused_rmsnorm_qkv")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            elif op_name == "packed_qkv":
                # inputs: [normed_x, w_qkv]
                if len(inputs) < 2:
                    raise ValueError("packed_qkv requires 2 inputs: [normed_x, w_qkv]")
                x = inputs[0].device_handle
                w_buf = inputs[1]
                qw = getattr(w_buf, "quant_weight", None)
                if qw is None and hasattr(w_buf.device_handle, "scales"):
                    qw = w_buf.device_handle

                if qw is not None:
                    w = qw.weight
                    if hasattr(w, "dtype") and w.dtype == mx.uint8:
                        w = w.view(mx.uint32)
                        mx.eval(w)
                    scales = qw.scales
                    biases = qw.biases
                    if biases is not None and scales is not None and hasattr(biases, "shape") and hasattr(scales, "shape"):
                        if biases.shape != scales.shape:
                            if biases.ndim == 1 and biases.shape[0] == scales.shape[0]:
                                biases = mx.broadcast_to(biases[:, None], scales.shape)
                            else:
                                biases = None
                    out = mx.quantized_matmul(
                        x,
                        w,
                        scales=scales,
                        biases=biases,
                        transpose=True,
                        group_size=qw.group_size,
                        bits=qw.bits,
                    )
                else:
                    w_qkv = w_buf.device_handle
                    out = mx.matmul(x, w_qkv.T)
                mx.eval(out)
                out_name = kwargs.get("output_name", f"{inputs[0].tensor_name}_packed_qkv")
                return DeviceBuffer(
                    tensor_name=out_name,
                    size_bytes=out.nbytes,
                    data=out,
                    is_resident=True,
                    last_used_step=time.monotonic(),
                    device_handle=out,
                )
            else:
                raise NotImplementedError(f"Unsupported operation '{op_name}' on AppleSiliconDeviceBackend")
        except Exception as e:
            raise DeviceMemoryError(f"Apple Silicon operation '{op_name}' failed: {e}") from e

    def synchronize(self) -> None:
        """Synchronize accelerator operations."""
        # In MLX, mx.eval() synchronizes evaluated streams.
        # mx.synchronize() or evaluate active queue
        if hasattr(self._mx, "synchronize"):
            self._mx.synchronize()
