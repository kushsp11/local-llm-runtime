"""Tests for M13 MPSGraph framework availability, capability inspection, and fallback."""

import ctypes
import pytest


def test_mpsgraph_framework_load():
    """Verify MetalPerformanceShadersGraph framework loads cleanly via dynamic linker."""
    try:
        libmpsg = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/MetalPerformanceShadersGraph.framework/MetalPerformanceShadersGraph"
        )
        assert libmpsg is not None
    except Exception as e:
        pytest.skip(f"MPSGraph framework not available on host system: {e}")


def test_mpsgraph_class_instantiation():
    """Verify MPSGraph Objective-C class can be located and instantiated."""
    libobjc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.dylib")
    sel = libobjc.sel_registerName
    sel.restype = ctypes.c_void_p
    sel.argtypes = [ctypes.c_char_p]

    objc_getClass = libobjc.objc_getClass
    objc_getClass.restype = ctypes.c_void_p
    objc_getClass.argtypes = [ctypes.c_char_p]

    msg_ptr = ctypes.cast(
        libobjc.objc_msgSend,
        ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p),
    )

    MPSGraphClass = objc_getClass(b"MPSGraph")
    assert MPSGraphClass is not None
    graph = msg_ptr(msg_ptr(MPSGraphClass, sel(b"alloc")), sel(b"init"))
    assert graph is not None
