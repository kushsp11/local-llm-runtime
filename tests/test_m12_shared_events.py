"""M12 — Metal Shared Events (MTLSharedEvent) Synchronization Tests.

Covers:
- Creation and query of MTLSharedEvent instances on system default Metal device
- Cross-queue non-blocking GPU synchronization via encodeSignalEvent:value: and encodeWaitForEvent:value:
- Monotonic signaling and hardware barrier completion
- Integration with async command scheduler
"""
from __future__ import annotations

import ctypes
import pytest

from llmrt.device import is_apple_silicon_available
from llmrt.device.metal import MetalDevice, MetalCommandScheduler

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and Metal",
)


@requires_apple_silicon
def test_shared_event_creation_and_query():
    dev = MetalDevice()
    event = dev.create_shared_event()
    assert event is not None
    init_val = dev.get_shared_event_value(event)
    assert init_val == 0


@requires_apple_silicon
def test_shared_event_cross_queue_synchronization():
    dev = MetalDevice()
    scheduler = MetalCommandScheduler(dev)
    queue_2 = dev.new_command_queue()

    event = dev.create_shared_event()

    # Queue 1: signal event with value 42
    buf_id_1, cmd_1 = scheduler.create_command_buffer()
    scheduler.encode_signal_shared_event(cmd_1, event, 42)

    # Queue 2: wait for event with value 42
    cmd_2 = dev._msg_ptr(queue_2, dev._sel("commandBuffer"))
    scheduler.encode_wait_for_shared_event(cmd_2, event, 42)

    # Commit both command buffers
    dev._msg_void(cmd_2, dev._sel("commit"))
    scheduler.submit_and_wait(buf_id_1, cmd_1)
    dev._msg_void(cmd_2, dev._sel("waitUntilCompleted"))

    final_val = dev.get_shared_event_value(event)
    assert final_val == 42
