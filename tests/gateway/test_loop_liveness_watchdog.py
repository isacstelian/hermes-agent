"""Gateway event-loop freeze backstops for issue #69089."""

from __future__ import annotations

import asyncio
import pathlib
import inspect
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


def test_loop_liveness_watchdog_responsive_probe_does_not_fire():
    loop = _immediate_loop()
    exit_codes = []

    with (
        patch("gateway.shutdown_watchdog.faulthandler.dump_traceback") as dump,
        patch("gateway.shutdown_watchdog.os._exit", side_effect=exit_codes.append),
    ):
        handle = start_loop_liveness_watchdog(
            loop, probe_interval=0.01, probe_timeout=0.01, max_strikes=2
        )
        assert handle is not None
        deadline = time.monotonic() + 2.0
        while loop.call_soon_threadsafe.call_count < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        handle.stop()
        handle.join(timeout=1.0)

    assert loop.call_soon_threadsafe.call_count >= 3
    assert not handle.is_alive()
    dump.assert_not_called()
    assert exit_codes == []


def test_loop_liveness_watchdog_exits_after_consecutive_misses():
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    fired = threading.Event()
    exit_codes = []

    def fake_exit(code: int) -> None:
        exit_codes.append(code)
        fired.set()

    with (
        patch("gateway.shutdown_watchdog.faulthandler.dump_traceback") as dump,
        patch("gateway.shutdown_watchdog.os._exit", side_effect=fake_exit),
    ):
        handle = start_loop_liveness_watchdog(
            loop, probe_interval=0.01, probe_timeout=0.01, max_strikes=2
        )
        assert handle is not None
        assert fired.wait(timeout=2.0), "loop liveness watchdog did not fire"
        handle.join(timeout=1.0)

    assert not handle.is_alive()
    assert loop.call_soon_threadsafe.call_count == 2
    dump.assert_called_once_with(all_threads=True)
    assert exit_codes == [75]


def test_loop_liveness_watchdog_stop_during_critical_log_disarms_hard_exit():
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    handle_ready = threading.Event()
    handle_ref = {}
    exit_codes = []

    def stop_during_critical(*_args) -> None:
        assert handle_ready.wait(timeout=2.0)
        handle_ref["handle"].stop()

    with (
        patch(
            "gateway.shutdown_watchdog.logger.critical",
            side_effect=stop_during_critical,
        ) as critical,
        patch("gateway.shutdown_watchdog.faulthandler.dump_traceback"),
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
    assert exit_codes == []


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


def test_loop_liveness_watchdog_recovery_resets_strikes():
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    four_probes = threading.Event()

    def alternate_response(callback) -> None:
        count = loop.call_soon_threadsafe.call_count
        if count in {2, 4}:
            callback()
        if count >= 4:
            four_probes.set()

    loop.call_soon_threadsafe.side_effect = alternate_response
    with (
        patch("gateway.shutdown_watchdog.faulthandler.dump_traceback") as dump,
        patch("gateway.shutdown_watchdog.os._exit") as hard_exit,
    ):
        handle = start_loop_liveness_watchdog(
            loop, probe_interval=0.01, probe_timeout=0.01, max_strikes=2
        )
        assert handle is not None
        assert four_probes.wait(
            timeout=2.0
        ), "watchdog did not complete recovery probes"
        handle.stop()
        handle.join(timeout=1.0)

    assert not handle.is_alive()
    dump.assert_not_called()
    hard_exit.assert_not_called()


def test_loop_liveness_watchdog_stop_exits_thread_and_stops_probes():
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    first_probe = threading.Event()
    loop.call_soon_threadsafe.side_effect = lambda callback: first_probe.set()

    handle = start_loop_liveness_watchdog(
        loop, probe_interval=0.01, probe_timeout=0.5, max_strikes=10
    )
    assert handle is not None
    assert first_probe.wait(timeout=2.0)
    handle.stop()
    handle.join(timeout=1.0)
    calls_after_stop = loop.call_soon_threadsafe.call_count
    time.sleep(0.05)

    assert not handle.is_alive()
    assert loop.call_soon_threadsafe.call_count == calls_after_stop


def test_loop_liveness_guards_config_can_disable():
    """gateway.loop_watchdog: false must skip arming both guards."""
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._loop_floor_timer_handle = None
    runner._loop_liveness_watchdog = None
    runner.config = MagicMock()
    runner.config.loop_watchdog = False
    loop = MagicMock(spec=asyncio.AbstractEventLoop)

    with (
        patch("gateway.run._arm_loop_floor_timer") as arm_floor,
        patch("gateway.run.start_loop_liveness_watchdog") as start_watchdog,
    ):
        runner._start_loop_liveness_guards(loop)

    arm_floor.assert_not_called()
    start_watchdog.assert_not_called()
    assert runner._loop_floor_timer_handle is None
    assert runner._loop_liveness_watchdog is None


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


@pytest.mark.asyncio
async def test_loop_liveness_watchdog_detects_real_loop_sync_freeze():
    loop = asyncio.get_running_loop()
    fired = threading.Event()
    exit_codes = []

    def fake_exit(code: int) -> None:
        exit_codes.append(code)
        fired.set()

    with (
        patch("gateway.shutdown_watchdog.faulthandler.dump_traceback") as dump,
        patch("gateway.shutdown_watchdog.os._exit", side_effect=fake_exit),
    ):
        handle = start_loop_liveness_watchdog(
            loop, probe_interval=0.02, probe_timeout=0.03, max_strikes=2
        )
        assert handle is not None
        await asyncio.sleep(0.03)
        time.sleep(0.25)
        assert fired.wait(timeout=1.0), "watchdog did not detect the frozen real loop"
        handle.stop()
        handle.join(timeout=1.0)

    dump.assert_called_once_with(all_threads=True)
    assert exit_codes == [75]


@pytest.mark.asyncio
async def test_loop_liveness_watchdog_leaves_responsive_real_loop_running():
    loop = asyncio.get_running_loop()
    with (
        patch("gateway.shutdown_watchdog.faulthandler.dump_traceback") as dump,
        patch("gateway.shutdown_watchdog.os._exit") as hard_exit,
    ):
        handle = start_loop_liveness_watchdog(
            loop, probe_interval=0.02, probe_timeout=0.03, max_strikes=2
        )
        assert handle is not None
        await asyncio.sleep(0.25)
        handle.stop()
        handle.join(timeout=1.0)

    assert not handle.is_alive()
    dump.assert_not_called()
    hard_exit.assert_not_called()


def test_loop_floor_timer_reschedules_until_cancelled():
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    scheduled = []

    def fake_call_later(delay, callback):
        timer = MagicMock(spec=asyncio.TimerHandle)
        scheduled.append((delay, callback, timer))
        return timer

    loop.call_later.side_effect = fake_call_later
    handle = _arm_loop_floor_timer(loop, interval=5.0)

    assert len(scheduled) == 1
    assert scheduled[0][0] == 5.0
    scheduled[0][1]()
    assert len(scheduled) == 2
    assert scheduled[1][0] == 5.0

    handle.cancel()
    scheduled[1][2].cancel.assert_called_once_with()
    scheduled[1][1]()
    assert len(scheduled) == 2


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
