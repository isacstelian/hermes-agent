"""Cron stays held while configured messaging platforms have no live adapter."""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
import types

from gateway.config import Platform


class _CapturedTicker:
    starts: list[dict] = []
    on_start = None

    def __init__(self, target, *, args=(), kwargs=None, stop_event=None, name="cron"):
        self._target = target
        self._args = args
        self._kwargs = dict(kwargs or {})
        self._started = False
        self._stop_event = stop_event

    def start(self):
        self._started = True
        self.starts.append(self._kwargs)
        if type(self).on_start is not None:
            type(self).on_start()

    def is_alive(self):
        return self._started

    def restart_if_dead(self):
        return False


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _runner(tmp_path, *, messaging_platforms: int):
    home = tmp_path / "board"
    (home / "cron").mkdir(parents=True)
    jobs = home / "cron" / "jobs.json"
    jobs.write_text('[{"id":"board-job","next_run_at":"2026-12-15T00:00:00+00:00"}]\n')
    with sqlite3.connect(home / "cron" / "deliveries.db") as db:
        db.execute("CREATE TABLE marker (value TEXT NOT NULL)")
        db.execute("INSERT INTO marker VALUES ('before')")
        db.commit()
    return types.SimpleNamespace(
        config=types.SimpleNamespace(platforms={Platform.TELEGRAM: types.SimpleNamespace(enabled=True)}),
        adapters={},
        _profile_adapters=None,
        _primary_profile_name="default",
        _draining=False,
        _external_drain_active=False,
        _startup_messaging_platform_count=messaging_platforms,
        _startup_connected_messaging_count=0,
    ), jobs, home / "cron" / "deliveries.db"


def test_configured_messaging_platform_holds_cron_until_reconnect(tmp_path, monkeypatch, caplog):
    """A due BOARD store is untouched until the first messaging adapter connects."""
    from cron import scheduler_thread
    from gateway import run as gateway_run

    _CapturedTicker.starts = []
    _CapturedTicker.on_start = None
    monkeypatch.setattr(scheduler_thread, "SupervisedTickerThread", _CapturedTicker)
    monkeypatch.setattr(gateway_run, "_cron_tick_profile_homes", lambda _cfg: [])
    monkeypatch.setattr(gateway_run, "_start_gateway_housekeeping", lambda *_a, **_kw: None)
    runner, jobs, deliveries = _runner(tmp_path, messaging_platforms=1)
    from cron import delivery_queue
    monkeypatch.setattr(delivery_queue, "DELIVERY_DB", deliveries)
    _CapturedTicker.on_start = lambda: delivery_queue.enqueue(
        "board-execution", {"id": "board-job"}, "held failure", for_failure=True
    )
    before = (_sha256(jobs), _sha256(deliveries))

    async def start():
        return gateway_run._start_gateway_start_cron_and_housekeeping(runner)

    with caplog.at_level("INFO", logger="gateway.run"):
        cron_stop, _provider, _ticker, _housekeeping = asyncio.run(start())

    assert _CapturedTicker.starts == []
    assert (_sha256(jobs), _sha256(deliveries)) == before
    assert any("cron held: no messaging adapter connected for 1 configured platform(s)" in r.message
               for r in caplog.records)

    runner._start_held_cron()
    assert len(_CapturedTicker.starts) == 1
    assert delivery_queue.get_status("board-execution")["status"] == "pending"
    cron_stop.set()


def test_zero_enabled_messaging_platforms_still_start_cron(tmp_path, monkeypatch):
    from cron import scheduler_thread
    from gateway import run as gateway_run

    _CapturedTicker.starts = []
    _CapturedTicker.on_start = None
    monkeypatch.setattr(scheduler_thread, "SupervisedTickerThread", _CapturedTicker)
    monkeypatch.setattr(gateway_run, "_cron_tick_profile_homes", lambda _cfg: [])
    monkeypatch.setattr(gateway_run, "_start_gateway_housekeeping", lambda *_a, **_kw: None)
    runner, _jobs, _deliveries = _runner(tmp_path, messaging_platforms=0)

    async def start():
        return gateway_run._start_gateway_start_cron_and_housekeeping(runner)

    cron_stop, _provider, _ticker, _housekeeping = asyncio.run(start())

    assert len(_CapturedTicker.starts) == 1
    cron_stop.set()


def test_live_secondary_adapter_seen_before_cron_hold_setup(tmp_path, monkeypatch):
    """A reconnect published before bootstrap installs the release callback still starts cron."""
    from cron import scheduler_thread
    from gateway import run as gateway_run

    _CapturedTicker.starts = []
    monkeypatch.setattr(scheduler_thread, "SupervisedTickerThread", _CapturedTicker)
    monkeypatch.setattr(gateway_run, "_cron_tick_profile_homes", lambda _cfg: [])
    monkeypatch.setattr(gateway_run, "_start_gateway_housekeeping", lambda *_a, **_kw: None)
    runner, _jobs, _deliveries = _runner(tmp_path, messaging_platforms=1)
    runner._profile_adapters = {"coder": {Platform.TELEGRAM: object()}}

    async def start():
        return gateway_run._start_gateway_start_cron_and_housekeeping(runner)

    cron_stop, *_rest = asyncio.run(start())
    assert runner._cron_started is True
    assert runner._cron_held is False
    assert len(_CapturedTicker.starts) == 1
    cron_stop.set()


def test_real_start_with_missing_telegram_adapter_holds_profile_cron(tmp_path, monkeypatch, caplog):
    """The requirements-not-met startup path leaves the profile cron stores byte-for-byte unchanged."""
    import hashlib

    from gateway.config import GatewayConfig, PlatformConfig
    from gateway.run import GatewayRunner

    home = tmp_path / "board"
    (home / "cron").mkdir(parents=True)
    jobs = home / "cron" / "jobs.json"
    deliveries = home / "cron" / "deliveries.db"
    jobs.write_text('[{"id":"board-job","next_run_at":"2026-12-15T00:00:00+00:00"}]\n')
    deliveries.write_bytes(b"before\n")
    before = tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in (jobs, deliveries))

    monkeypatch.setenv("HERMES_HOME", str(home))
    from cron import scheduler_thread
    monkeypatch.setattr(scheduler_thread, "SupervisedTickerThread", _CapturedTicker)
    from gateway import run as gateway_run
    monkeypatch.setattr(gateway_run, "_cron_tick_profile_homes", lambda _cfg: [])
    monkeypatch.setattr(gateway_run, "_start_gateway_housekeeping", lambda *_a, **_kw: None)
    runner = GatewayRunner(GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")},
        sessions_dir=home / "sessions",
    ))
    monkeypatch.setattr(runner, "_create_adapter", lambda *_args: None)
    async def no_secondary_profiles():
        return 0
    monkeypatch.setattr(runner, "_start_secondary_profile_adapters", no_secondary_profiles)
    _CapturedTicker.starts = []

    async def start():
        assert await runner.start() is True
        return gateway_run._start_gateway_start_cron_and_housekeeping(runner)

    with caplog.at_level("WARNING", logger="gateway.run"):
        cron_stop, *_rest = asyncio.run(start())
    try:
        assert runner._cron_started is False
        assert _CapturedTicker.starts == []
        assert tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in (jobs, deliveries)) == before
        assert any("cron held" in record.message for record in caplog.records)
    finally:
        cron_stop.set()
        asyncio.run(runner.stop())
