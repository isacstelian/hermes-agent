"""Shared SQLite media usage ledger and monthly budget helpers."""
from __future__ import annotations

import argparse
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

_SCHEMA = """CREATE TABLE IF NOT EXISTS media_usage (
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


def _default_path() -> Path:
    try:
        from hermes_constants import get_hermes_home
        home = Path(get_hermes_home())
    except Exception:  # health: allow BLE001 -- path lookup only: a failed HERMES_HOME lookup falls back to a ledger in the working directory; agenti-hermes-imac#1431
        return Path("media-usage.sqlite")
    if home.parent.name == "profiles":
        return home.parent.parent / "shared" / "media-usage.sqlite"
    return home / "shared" / "media-usage.sqlite"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _connect(path: str | Path | None) -> sqlite3.Connection:
    target = Path(path or _default_path()).expanduser()
    target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    conn = sqlite3.connect(target, timeout=30.0, check_same_thread=False)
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
    conn.executescript(_SCHEMA)
    conn.commit()
    return conn


def _month_spend_conn(conn: sqlite3.Connection, month: str, now: datetime | None = None) -> float:
    cutoff = _iso((now or _utc_now()) - timedelta(minutes=15))
    row = conn.execute(
        "SELECT COALESCE(SUM(cost_eur), 0) FROM media_usage "
        "WHERE month_utc = ? AND status != 'refused_budget' "
        "AND NOT (status = 'pending' AND ts_utc < ?)", (month, cutoff)).fetchone()
    return float(row[0] or 0)


def record_usage(path: str | Path | None = None, *, profile: str, platform: str, chat_id: str | None,
                 user_id: str | None, feature: str, provider: str | None, model: str | None, units: float,
                 credits: float, cost_eur: float, status: str, token: str | None = None,
                 ts: datetime | None = None) -> int:
    now = ts or _utc_now()
    conn = _connect(path)
    try:
        cur = conn.execute(
            "INSERT INTO media_usage(ts_utc,day_utc,month_utc,profile,platform,chat_id,user_id,feature,provider,model,units,credits,cost_eur,status,token,updated_utc) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (_iso(now), now.date().isoformat(), now.strftime("%Y-%m"), str(profile), str(platform),
             None if chat_id is None else str(chat_id), None if user_id is None else str(user_id), str(feature),
             None if provider is None else str(provider), None if model is None else str(model), float(units),
             float(credits), float(cost_eur), str(status), token, _iso(now)))
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def reserve_usage(path: str | Path | None = None, *, monthly_eur: float, estimated_eur: float,
                  profile: str, platform: str, chat_id: str | None, user_id: str | None,
                  feature: str, units: float, credits: float, token: str | None = None,
                  provider: str | None = None, model: str | None = None,
                  ts: datetime | None = None) -> tuple[bool, int]:
    """Atomically reserve a pending row, or write a zero-cost budget refusal."""
    now = ts or _utc_now()
    month = now.strftime("%Y-%m")
    conn = _connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        if _month_spend_conn(conn, month, now) + float(estimated_eur) > float(monthly_eur):
            cur = conn.execute(
                "INSERT INTO media_usage(ts_utc,day_utc,month_utc,profile,platform,chat_id,user_id,feature,provider,model,units,credits,cost_eur,status,token,updated_utc) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (_iso(now), now.date().isoformat(), month, str(profile), str(platform), chat_id, user_id,
                 feature, provider, model, float(units), float(credits), 0.0, "refused_budget", token, _iso(now)))
            conn.commit()
            return False, int(cur.lastrowid)
        cur = conn.execute(
            "INSERT INTO media_usage(ts_utc,day_utc,month_utc,profile,platform,chat_id,user_id,feature,provider,model,units,credits,cost_eur,status,token,updated_utc) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (_iso(now), now.date().isoformat(), month, str(profile), str(platform), chat_id, user_id,
             feature, provider, model, float(units), float(credits), float(estimated_eur), "pending", token, _iso(now)))
        conn.commit()
        return True, int(cur.lastrowid)
    finally:
        conn.close()


def update_usage(path: str | Path | None, row_id: int, *, status: str, provider: str | None = None,
                 model: str | None = None, units: float | None = None, credits: float | None = None,
                 cost_eur: float = 0.0) -> None:
    conn = _connect(path)
    try:
        sql = "UPDATE media_usage SET status=?, provider=?, model=?, cost_eur=?, updated_utc=?"
        values: list[Any] = [status, provider, model, float(cost_eur), _iso(_utc_now())]
        if units is not None:
            sql += ", units=?"
            values.append(float(units))
        if credits is not None:
            sql += ", credits=?"
            values.append(float(credits))
        sql += " WHERE id=?"
        values.append(row_id)
        for attempt in range(4):
            try:
                conn.execute(sql, values)
                conn.commit()
                break
            except sqlite3.OperationalError as exc:
                conn.rollback()
                if ("locked" not in str(exc).lower() and "busy" not in str(exc).lower()) or attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        conn.close()


def month_spend_eur(path: str | Path | None = None, month: str | None = None) -> float:
    month = month or _utc_now().strftime("%Y-%m")
    conn = _connect(path)
    try:
        return _month_spend_conn(conn, month)
    finally:
        conn.close()


def budget_allows(path_or_estimated: str | Path | float, estimated_eur: float | None = None,
                  monthly_eur: float | None = None, month: str | None = None) -> bool:
    if estimated_eur is None:
        path, estimated = None, float(path_or_estimated)
    else:
        path, estimated = path_or_estimated, float(estimated_eur)
    return month_spend_eur(path, month) + estimated <= float(monthly_eur if monthly_eur is not None else 150)


def report(path: str | Path, month: str | None = None) -> list[tuple[Any, ...]]:
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"Registrul media nu există: {target}")
    conn = _connect(target)
    try:
        where = "WHERE status != 'refused_budget' AND NOT (status = 'pending' AND ts_utc < ?)"
        args: list[Any] = [_iso(_utc_now() - timedelta(minutes=15))]
        if month:
            where += " AND month_utc=?"
            args.append(month)
        sql = "SELECT day_utc, profile, user_id, feature, SUM(units), SUM(credits), SUM(cost_eur), COUNT(*) FROM media_usage " + where + " GROUP BY day_utc, profile, user_id, feature ORDER BY day_utc, profile, user_id, feature"
        rows = conn.execute(sql, args).fetchall()
        return rows
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("report",))
    parser.add_argument("--month")
    parser.add_argument("--ledger", "--path", dest="ledger")
    args = parser.parse_args(argv)
    target = Path(args.ledger).expanduser() if args.ledger else _default_path()
    try:
        rows = report(target, args.month)
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    print("day_utc\tprofile\tuser_id\tfeature\tunits\tcredits\tcost_eur\tcount")
    for row in rows:
        print("\t".join(str(value) for value in row))
    print("TOTAL\t\t\t\t\t\t" + str(sum(float(row[6]) for row in rows)) + "\t")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
