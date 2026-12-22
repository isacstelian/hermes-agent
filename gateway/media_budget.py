"""Shared SQLite media usage ledger and monthly budget helpers."""
from __future__ import annotations

import argparse
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS media_usage (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 ts_utc TEXT NOT NULL, day_utc TEXT NOT NULL, month_utc TEXT NOT NULL,
 profile TEXT NOT NULL, platform TEXT NOT NULL, chat_id TEXT NOT NULL, user_id TEXT NOT NULL,
 feature TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, units REAL NOT NULL,
 credits REAL NOT NULL, cost_eur REAL NOT NULL, status TEXT NOT NULL, token TEXT
)
"""


def _default_path() -> Path:
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home()) / "media-usage.sqlite"
    except Exception:
        return Path("media-usage.sqlite")


def _connect(path: str | Path | None) -> sqlite3.Connection:
    path = Path(path or _default_path()).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    conn = sqlite3.connect(path, timeout=30.0)
    conn.execute("PRAGMA busy_timeout=30000")
    for attempt in range(10):
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            break
        except sqlite3.OperationalError:
            if attempt == 9:
                conn.close()
                raise
            time.sleep(0.01 * (attempt + 1))
    conn.execute(_SCHEMA)
    conn.commit()
    return conn


def record_usage(path: str | Path | None = None, *, profile: str, platform: str, chat_id: str,
                 user_id: str, feature: str, provider: str, model: str, units: float,
                 credits: float, cost_eur: float, status: str, token: str | None = None,
                 ts: datetime | None = None) -> None:
    now = ts or datetime.now(UTC)
    conn = _connect(path)
    try:
        conn.execute(
            "INSERT INTO media_usage(ts_utc,day_utc,month_utc,profile,platform,chat_id,user_id,feature,provider,model,units,credits,cost_eur,status,token) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (now.isoformat(), now.date().isoformat(), now.strftime("%Y-%m"), str(profile), str(platform),
             str(chat_id), str(user_id), str(feature), str(provider), str(model), float(units),
             float(credits), float(cost_eur), str(status), token))
        conn.commit()
    finally:
        conn.close()


def month_spend_eur(path: str | Path | None = None, month: str | None = None) -> float:
    month = month or datetime.now(UTC).strftime("%Y-%m")
    conn = _connect(path)
    try:
        return float(conn.execute("SELECT COALESCE(SUM(cost_eur),0) FROM media_usage WHERE month_utc=?", (month,)).fetchone()[0])
    finally:
        conn.close()


def budget_allows(path_or_estimated: str | Path | float, estimated_eur: float | None = None,
                  monthly_eur: float | None = None, month: str | None = None) -> bool:
    if estimated_eur is None:
        path, estimated = None, float(path_or_estimated)
        monthly = float(monthly_eur if monthly_eur is not None else 150)
    else:
        path, estimated = path_or_estimated, float(estimated_eur)
        monthly = float(monthly_eur if monthly_eur is not None else 150)
    return month_spend_eur(path, month) + estimated <= monthly


def report(path: str | Path, month: str | None = None) -> list[tuple[Any, ...]]:
    conn = _connect(path)
    try:
        sql = "SELECT day_utc, profile, user_id, feature, SUM(units), SUM(credits), SUM(cost_eur), COUNT(*) FROM media_usage"
        args: tuple[Any, ...] = ()
        if month:
            sql += " WHERE month_utc=?"
            args = (month,)
        sql += " GROUP BY day_utc, profile, user_id, feature ORDER BY day_utc, profile, user_id, feature"
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--month")
    parser.add_argument("--path", default="media-usage.sqlite")
    args = parser.parse_args(argv)
    for row in report(args.path, args.month):
        print("\t".join(str(value) for value in row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
