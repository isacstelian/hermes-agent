"""Contracts for the shared media ledger used by both release branches."""
from __future__ import annotations

import multiprocessing
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gateway.media_budget import month_spend_eur, report, reserve_usage, update_usage

_SCHEMA_SQL = """CREATE TABLE IF NOT EXISTS media_usage (
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  ts_utc       TEXT NOT NULL,
  day_utc      TEXT NOT NULL,
  month_utc    TEXT NOT NULL,
  profile      TEXT NOT NULL,
  platform     TEXT NOT NULL,
  chat_id      TEXT,
  user_id      TEXT,
  feature      TEXT NOT NULL,
  provider     TEXT,
  model        TEXT,
  units        REAL NOT NULL DEFAULT 0,
  credits      REAL NOT NULL DEFAULT 0,
  cost_eur     REAL NOT NULL DEFAULT 0,
  status       TEXT NOT NULL,
  token        TEXT,
  updated_utc  TEXT
);
CREATE INDEX IF NOT EXISTS media_usage_month ON media_usage(month_utc, status);"""


def _reserve_worker(path: str, queue) -> None:
    queue.put(reserve_usage(path, monthly_eur=0.01, estimated_eur=0.01, profile="p",
                            platform="telegram", chat_id="c", user_id="u", feature="audio",
                            units=1, credits=1, token="t"))


def test_ledger_schema_and_sum_compatibility(tmp_path):
    path = tmp_path / "shared" / "media.sqlite"
    path.parent.mkdir()
    conn = sqlite3.connect(path)
    conn.executescript(_SCHEMA_SQL)
    conn.execute("INSERT INTO media_usage(ts_utc,day_utc,month_utc,profile,platform,feature,units,credits,cost_eur,status) VALUES(?,?,?,?,?,?,?,?,?,?)",
                 ("2026-12-22T00:00:00Z", "2026-12-22", "2026-12", "p", "telegram", "audio", 1, 1, .2, "ok"))
    conn.execute("INSERT INTO media_usage(ts_utc,day_utc,month_utc,profile,platform,feature,units,credits,cost_eur,status) VALUES(?,?,?,?,?,?,?,?,?,?)",
                 ("2026-12-22T00:00:00Z", "2026-12-22", "2026-12", "p", "telegram", "audio", 1, 1, .3, "fallback"))
    conn.execute("INSERT INTO media_usage(ts_utc,day_utc,month_utc,profile,platform,feature,units,credits,cost_eur,status) VALUES(?,?,?,?,?,?,?,?,?,?)",
                 ("2026-12-22T00:00:00Z", "2026-12-22", "2026-12", "p", "telegram", "audio", 1, 1, .4, "failed"))
    conn.execute("INSERT INTO media_usage(ts_utc,day_utc,month_utc,profile,platform,feature,units,credits,cost_eur,status) VALUES(?,?,?,?,?,?,?,?,?,?)",
                 ("2026-12-22T00:00:00Z", "2026-12-22", "2026-12", "p", "telegram", "audio", 1, 1, 9, "refused_budget"))
    old = (datetime.now(UTC) - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ")
    conn.execute("INSERT INTO media_usage(ts_utc,day_utc,month_utc,profile,platform,feature,units,credits,cost_eur,status) VALUES(?,?,?,?,?,?,?,?,?,?)",
                 (old, old[:10], old[:7], "p", "telegram", "audio", 1, 1, 5, "pending"))
    conn.commit()
    conn.close()

    reserve_usage(path, monthly_eur=100, estimated_eur=0, profile="p", platform="telegram",
                  chat_id="c", user_id="u", feature="audio", units=1, credits=0, token="fresh")
    info = sqlite3.connect(path).execute("PRAGMA table_info(media_usage)").fetchall()
    assert [(row[1], row[2], row[3], row[4], row[5]) for row in info] == [
        ("id", "INTEGER", 0, None, 1), ("ts_utc", "TEXT", 1, None, 0),
        ("day_utc", "TEXT", 1, None, 0), ("month_utc", "TEXT", 1, None, 0),
        ("profile", "TEXT", 1, None, 0), ("platform", "TEXT", 1, None, 0),
        ("chat_id", "TEXT", 0, None, 0), ("user_id", "TEXT", 0, None, 0),
        ("feature", "TEXT", 1, None, 0), ("provider", "TEXT", 0, None, 0),
        ("model", "TEXT", 0, None, 0), ("units", "REAL", 1, "0", 0),
        ("credits", "REAL", 1, "0", 0), ("cost_eur", "REAL", 1, "0", 0),
        ("status", "TEXT", 1, None, 0), ("token", "TEXT", 0, None, 0),
        ("updated_utc", "TEXT", 0, None, 0)]
    assert month_spend_eur(path, "2026-12") == 0.9


def test_reservation_is_atomic_between_processes(tmp_path):
    path = str(tmp_path / "shared" / "media.sqlite")
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    processes = [ctx.Process(target=_reserve_worker, args=(path, queue)) for _ in range(2)]
    for process in processes:
        process.start()
    results = [queue.get(timeout=10) for _ in processes]
    for process in processes:
        process.join(timeout=10)
    assert sorted(result[0] for result in results) == [False, True]
    assert month_spend_eur(path) == 0.01


def test_report_missing_ledger_does_not_create_file(tmp_path):
    path = tmp_path / "missing.sqlite"
    result = __import__("gateway.media_budget", fromlist=["main"]).main(["report", "--ledger", str(path)])
    assert result != 0
    assert not path.exists()
