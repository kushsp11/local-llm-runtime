"""M11 — Command Buffer Scheduling, Dependencies, and Explicit Synchronization Tests.

Covers:
- Command buffer creation and lifecycle
- Explicit submit_and_wait synchronization
- Asynchronous submit_async + wait_until_completed
- Dependency graph tracking and ordering violation detection
- Host submission latency recording and telemetry event tracing
"""
from __future__ import annotations

import pytest

from llmrt.device import is_apple_silicon_available
from llmrt.device.metal import MetalDevice, MetalCommandScheduler

requires_apple_silicon = pytest.mark.skipif(
    not is_apple_silicon_available(),
    reason="Requires Apple Silicon hardware (arm64 on macOS) and Metal",
)


@requires_apple_silicon
def test_command_scheduler_creation_and_sync_submission():
    dev = MetalDevice()
    scheduler = MetalCommandScheduler(dev)
    assert scheduler.queue is not None
    assert scheduler.submitted_commands == 0
    assert scheduler.completed_commands == 0

    buf_id, cmd_buf = scheduler.create_command_buffer()
    assert buf_id == 1
    assert cmd_buf is not None

    dur = scheduler.submit_and_wait(buf_id, cmd_buf)
    assert dur >= 0.0
    assert scheduler.submitted_commands == 1
    assert scheduler.completed_commands == 1
    assert 1 in scheduler.completed_buffer_ids
    assert len(scheduler.trace_events) == 1
    ev = scheduler.trace_events[0]
    assert ev["command_buffer_id"] == 1
    assert ev["gpu_end"] >= ev["gpu_start"]


@requires_apple_silicon
def test_command_scheduler_async_submission():
    dev = MetalDevice()
    scheduler = MetalCommandScheduler(dev)

    buf_id, cmd_buf = scheduler.create_command_buffer()
    scheduler.submit_async(buf_id, cmd_buf)
    assert scheduler.submitted_commands == 1
    assert scheduler.completed_commands == 0

    scheduler.wait_until_completed(buf_id, cmd_buf)
    assert scheduler.completed_commands == 1
    assert buf_id in scheduler.completed_buffer_ids
    assert len(scheduler.trace_events) == 1


@requires_apple_silicon
def test_command_scheduler_dependency_enforcement():
    dev = MetalDevice()
    scheduler = MetalCommandScheduler(dev)

    buf_id_1, cmd_buf_1 = scheduler.create_command_buffer()
    buf_id_2, cmd_buf_2 = scheduler.create_command_buffer()

    # buf_id_2 depends on buf_id_1
    scheduler.add_dependency(buf_id_2, buf_id_1)

    # Submitting buf_id_2 before buf_id_1 must fail
    with pytest.raises(RuntimeError, match="Dependency violation"):
        scheduler.submit_and_wait(buf_id_2, cmd_buf_2)

    # Once buf_id_1 completes, buf_id_2 submission succeeds
    scheduler.submit_and_wait(buf_id_1, cmd_buf_1)
    dur = scheduler.submit_and_wait(buf_id_2, cmd_buf_2)
    assert dur >= 0.0
    assert scheduler.completed_commands == 2
