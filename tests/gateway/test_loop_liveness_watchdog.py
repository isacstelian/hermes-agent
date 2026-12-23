"""Gateway event-loop freeze backstops for issue #69089."""

from __future__ import annotations

import asyncio
import os
import pathlib
import inspect
import subprocess
import sys
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from gateway.shutdown_watchdog import (
    loop_heartbeat_forever,
    _arm_loop_floor_timer,
    start_loop_liveness_watchdog,
)


def _immediate_loop() -> MagicMock:
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    loop.call_soon_threadsafe.side_effect = lambda callback: callback()
    return loop


def test_loop_liveness_watchdog_stop_during_dump_disarms_hard_exit():
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    handle_ready = threading.Event()
    handle_ref = {}
    exit_codes = []

    def stop_during_dump(*_args, **_kwargs) -> None:
        assert handle_ready.wait(timeout=2.0)
        handle_ref["handle"].stop()

    with (
        patch("gateway.shutdown_watchdog.logger.critical") as critical,
        patch(
            "gateway.shutdown_watchdog.faulthandler.dump_traceback",
            side_effect=stop_during_dump,
        ) as dump,
        patch("gateway.shutdown_watchdog.os._exit", side_effect=exit_codes.append),
    ):
        handle = start_loop_liveness_watchdog(
            loop, probe_interval=0.01, probe_timeout=0.01, max_strikes=1
        )
        assert handle is not None
        handle_ref["handle"] = handle
        handle_ready.set()
        handle.join(timeout=2.0)

    assert not handle.is_alive()
    critical.assert_called_once()
    dump.assert_called_once_with(all_threads=True)
    assert exit_codes == []


def test_loop_liveness_watchdog_stop_during_final_miss_disarms_hard_exit():
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    probe_scheduled = threading.Event()
    release_probe = threading.Event()
    probe_event_ref = {}
    handle_ref = {}
    exit_codes = []

    class FinalStrikeLimit:
        def __gt__(self, _strikes: int) -> bool:
            # If strike evaluation is reached, keep recheck #2 from masking a
            # missing post-probe recheck #1 in this boundary test.
            handle_ref["handle"]._stop_event.clear()
            return False

    def hold_scheduled_probe(callback) -> None:
        probe_event_ref["event"] = callback.__self__
        probe_scheduled.set()
        assert release_probe.wait(timeout=2.0)

    loop.call_soon_threadsafe.side_effect = hold_scheduled_probe
    with (
        patch("gateway.shutdown_watchdog.logger.critical") as critical,
        patch("gateway.shutdown_watchdog.faulthandler.dump_traceback") as dump,
        patch("gateway.shutdown_watchdog.os._exit", side_effect=exit_codes.append),
    ):
        handle = start_loop_liveness_watchdog(
            loop,
            probe_interval=0.01,
            probe_timeout=0.01,
            max_strikes=FinalStrikeLimit(),
        )
        assert handle is not None
        handle_ref["handle"] = handle
        assert probe_scheduled.wait(timeout=2.0), "watchdog did not schedule a probe"

        def stop_during_miss() -> bool:
            handle.stop()
            return False

        probe_event_ref["event"].is_set = stop_during_miss
        release_probe.set()
        handle.join(timeout=1.0)

    assert not handle.is_alive()
    assert exit_codes == []
    critical.assert_not_called()
    dump.assert_not_called()


def test_loop_liveness_watchdog_stop_after_first_recheck_skips_final_actions():
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    probe_scheduled = threading.Event()
    release_probe = threading.Event()

    def hold_scheduled_probe(callback) -> None:
        probe_scheduled.set()
        assert release_probe.wait(timeout=2.0)

    loop.call_soon_threadsafe.side_effect = hold_scheduled_probe
    with (
        patch("gateway.shutdown_watchdog.logger.critical") as critical,
        patch("gateway.shutdown_watchdog.faulthandler.dump_traceback") as dump,
        patch("gateway.shutdown_watchdog.os._exit") as hard_exit,
    ):
        handle = start_loop_liveness_watchdog(
            loop, probe_interval=0.01, probe_timeout=0.01, max_strikes=1
        )
        assert handle is not None
        assert probe_scheduled.wait(timeout=2.0), "watchdog did not schedule a probe"

        original_is_set = handle._stop_event.is_set
        is_set_calls = 0

        def stop_on_final_recheck() -> bool:
            nonlocal is_set_calls
            is_set_calls += 1
            # With the forced immediate timeout: _wait_for_probe is call 1,
            # recheck #1 is call 2, and recheck #2 is call 3.
            if is_set_calls == 3:
                handle.stop()
            return original_is_set()

        handle._stop_event.is_set = stop_on_final_recheck
        with patch(
            "gateway.shutdown_watchdog.time.monotonic", side_effect=[0.0, 1.0]
        ):
            release_probe.set()
            handle.join(timeout=1.0)

    assert is_set_calls == 3
    assert not handle.is_alive()
    critical.assert_not_called()
    dump.assert_not_called()
    hard_exit.assert_not_called()


def test_gateway_config_loop_watchdog_round_trip():
    """loop_watchdog is a config.yaml knob: default on, nested-gateway form honored."""
    from gateway.config import GatewayConfig

    assert GatewayConfig.from_dict({}).loop_watchdog is True
    assert GatewayConfig.from_dict({"loop_watchdog": False}).loop_watchdog is False
    assert (
        GatewayConfig.from_dict(
            {"gateway": {"loop_watchdog": "off"}}
        ).loop_watchdog
        is False
    )
    config = GatewayConfig.from_dict({"loop_watchdog": False})
    assert config.to_dict()["loop_watchdog"] is False


def test_gateway_runner_liveness_guards_start_and_stop():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._loop_floor_timer_handle = None
    runner._loop_liveness_watchdog = None
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    floor_timer = MagicMock()
    watchdog = MagicMock()
    watchdog.is_alive.return_value = True

    with (
        patch(
            "gateway.run._arm_loop_floor_timer", return_value=floor_timer
        ) as arm_floor,
        patch(
            "gateway.run.start_loop_liveness_watchdog", return_value=watchdog
        ) as start_watchdog,
    ):
        runner._start_loop_liveness_guards(loop)

    arm_floor.assert_called_once_with(loop)
    start_watchdog.assert_called_once_with(loop)
    assert runner._loop_floor_timer_handle is floor_timer
    assert runner._loop_liveness_watchdog is watchdog

    runner._stop_loop_liveness_guards()

    watchdog.stop.assert_called_once_with()
    floor_timer.cancel.assert_called_once_with()
    assert runner._loop_liveness_watchdog is None
    assert runner._loop_floor_timer_handle is None
def test_heartbeat_write_does_not_block_the_loop_it_monitors():
    """The heartbeat write must not freeze the loop the watchdog is watching.

    ``write_loop_heartbeat`` ends in ``atomic_json_write`` -> ``os.fsync``, and on
    a stalling filesystem that fsync blocks whichever thread runs it. Run inline,
    that thread was the gateway loop — so the loop-liveness watchdog would time
    out its probe (10s, 3 strikes, a ~90-120s budget) and kill the loop for being
    unresponsive at the moment it was blocked inside the watchdog's own write. A
    WSL2 VHDX under io pressure was measured stalling a trivial stat-and-fsync
    probe at p99 31s, max 112s — longer than the whole budget.

    Bounded by a fixed sleep rather than an Event handshake on purpose: if the
    write ever goes back on-loop this fails on the tick count instead of hanging.
    """
    block_s = 0.30

    def slow_write(**_kwargs):
        time.sleep(block_s)
        return pathlib.Path("/dev/null")

    async def scenario() -> int:
        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            deadline = time.monotonic() + block_s
            while time.monotonic() < deadline:
                await asyncio.sleep(0.02)
                ticks += 1

        with patch(
            "gateway.shutdown_watchdog.write_loop_heartbeat", slow_write
        ):
            # should_continue False -> exactly one write, then return.
            hb = asyncio.create_task(
                loop_heartbeat_forever(interval_s=60.0, should_continue=lambda: False)
            )
            await ticker()
            await asyncio.wait_for(hb, timeout=5.0)
        return ticks

    ticks = asyncio.run(scenario())
    # Off-loop, the ticker gets roughly block_s / 0.02 ticks. Inline it gets at
    # most one, because the loop cannot run anything while fsync blocks it.
    assert ticks >= 5, (
        "the loop made only %d tick(s) while the heartbeat was writing — "
        "the write is blocking the loop again" % ticks
    )


def test_heartbeat_write_is_awaited_so_a_frozen_loop_still_goes_stale():
    """The staleness signal external monitors rely on must survive the fix.

    The docstring on ``loop_heartbeat_forever`` promises that a frozen loop lets the file
    age, which is how an outside supervisor notices. Handing the write to a thread
    keeps that promise only because the loop still *initiates* it and awaits it —
    fire-and-forget would refresh the file from a thread while the loop was
    wedged, destroying exactly that signal.
    """
    src = pathlib.Path(
        inspect.getsourcefile(loop_heartbeat_forever) or ""
    ).read_text()
    body = src[src.index("async def loop_heartbeat_forever("):]
    body = body[: body.index("\ndef ") if "\ndef " in body else len(body)]
    assert "await asyncio.to_thread(" in body, "the write is not handed to a thread"
    assert "create_task(" not in body, (
        "the heartbeat write is fire-and-forget; a frozen loop would keep the "
        "file fresh and the staleness signal would be lost"
    )


def test_loop_wakeup_scan_does_not_block_the_loop():
    """The ``/loop`` scan reads state.db every 15 s, so it must wait off the loop.

    On 2026-12-23 three gateways were restarted by the liveness watchdog with
    the main thread parked in ``SessionDB.list_meta_prefix``, called from
    ``_loop_wakeup_watcher`` while the disk was stalled.
    """
    from gateway.run import GatewayRunner

    block_s = 0.30
    scan_threads: list[int] = []
    scanning = threading.Event()

    def slow_scan():
        scan_threads.append(threading.get_ident())
        scanning.set()
        time.sleep(block_s)
        runner._running = False
        return []

    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {}
    real_sleep = asyncio.sleep

    async def short_sleep(delay, *args):
        await real_sleep(min(delay, 0.02))

    async def scenario() -> int:
        ticks = 0
        watcher = asyncio.create_task(runner._loop_wakeup_watcher(interval=0.01))
        while not watcher.done():
            await real_sleep(0.02)
            if scanning.is_set() and not watcher.done():
                ticks += 1
        await watcher
        return ticks

    try:
        with (
            patch("hermes_cli.loops.list_active_loops", slow_scan),
            patch("gateway.run.asyncio.sleep", short_sleep),
        ):
            ticks = asyncio.run(asyncio.wait_for(scenario(), timeout=10.0))
    finally:
        runner._shutdown_executor()

    assert scan_threads and threading.get_ident() not in scan_threads
    assert ticks >= 5, "the loop made only %d tick(s) during the /loop scan" % ticks


_BLOCKED_DISK_PROCESS = """
import asyncio, os, sys, time

import hermes_cli.loops
from gateway import shutdown_watchdog
from gateway.run import GatewayRunner
from hermes_state import SessionDB

BLOCK_S = 3.0
real_sleep = asyncio.sleep


async def main(case):
    if case == "heartbeat":
        # Only the heartbeat's write stalls. The guard records its exit with an
        # fsync too, and stalling that one would let the loop finish first.
        real_fsync, stalls = os.fsync, iter([BLOCK_S])

        def blocked_fsync(fd):
            time.sleep(next(stalls, 0))
            real_fsync(fd)

        os.fsync = blocked_fsync
        work = shutdown_watchdog.loop_heartbeat_forever(
            interval_s=60.0, should_continue=lambda: False
        )
    else:
        runner = GatewayRunner.__new__(GatewayRunner)
        runner._running, runner.adapters = True, {}

        def blocked_read(_db, _prefix):
            time.sleep(BLOCK_S)
            runner._running = False
            return []

        SessionDB.list_meta_prefix = blocked_read
        asyncio.sleep = lambda delay, *a: real_sleep(min(delay, 0.01), *a)
        work = runner._loop_wakeup_watcher(interval=0.01)
    # The real guard, with a budget of about a second: a third of the stall.
    guard = shutdown_watchdog.start_loop_liveness_watchdog(
        asyncio.get_running_loop(), probe_interval=0.05, probe_timeout=0.3
    )
    started = time.monotonic()
    await work
    guard.stop()
    print("alive after", "%.1f" % (time.monotonic() - started))


asyncio.run(main(sys.argv[1]))
"""


@pytest.mark.parametrize("case", ["heartbeat", "loop_scan"])
def test_process_survives_a_blocked_disk(case, tmp_path):
    """A real process keeps running while the disk blocks past the guard's budget.

    The two cases are the stacks of 2026-12-23, 04:27 and 03:35. Before the
    fixes the guard ended the process with exit code 75.
    """
    root = pathlib.Path(__file__).resolve().parents[2]
    env = {**os.environ, "HERMES_HOME": str(tmp_path), "PYTHONPATH": str(root)}
    done = subprocess.run(
        [sys.executable, "-c", _BLOCKED_DISK_PROCESS, case],
        cwd=root, env=env, capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert float(done.stdout.split()[-1]) >= 3.0, "the disk was never blocked"
