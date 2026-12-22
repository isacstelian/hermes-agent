"""Shared SQLite ledger for billable media generation."""

from __future__ import annotations

import argparse
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home


def _default_path() -> Path:
    return get_hermes_home() / "media-usage.sqlite"


class MediaBudget:
    def __init__(self, path: str | os.PathLike[str] | None = None, monthly_eur: float = 150.0):
        self.path = Path(path or _default_path()).expanduser()
        self.monthly_eur = float(monthly_eur)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:
            pass
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS media_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL, day_utc TEXT NOT NULL, month_utc TEXT NOT NULL,
                    profile TEXT NOT NULL, platform TEXT NOT NULL, chat_id TEXT NOT NULL,
                    user_id TEXT, feature TEXT NOT NULL, provider TEXT NOT NULL,
                    model TEXT, units REAL NOT NULL, credits REAL NOT NULL,
                    cost_eur REAL NOT NULL, status TEXT NOT NULL, token TEXT
                )"""
            )

    def month_spend_eur(self, month: str | None = None) -> float:
        month = month or datetime.now(timezone.utc).strftime("%Y-%m")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_eur), 0) FROM media_usage WHERE month_utc = ? AND status IN ('ok','fallback')",
                (month,),
            ).fetchone()
        return float(row[0] or 0)

    def budget_allows(self, estimated_eur: float) -> bool:
        return self.month_spend_eur() + max(0.0, float(estimated_eur)) <= self.monthly_eur

    def record_usage(self, **values: Any) -> None:
        now = datetime.now(timezone.utc)
        values = {
            "ts_utc": now.isoformat(), "day_utc": now.strftime("%Y-%m-%d"),
            "month_utc": now.strftime("%Y-%m"), "profile": os.getenv("HERMES_PROFILE", "default"),
            "platform": "", "chat_id": "", "user_id": None, "feature": "audio",
            "provider": "", "model": "", "units": 0, "credits": 0, "cost_eur": 0,
            "status": "ok", "token": None, **values,
        }
        columns = ("ts_utc", "day_utc", "month_utc", "profile", "platform", "chat_id", "user_id",
                   "feature", "provider", "model", "units", "credits", "cost_eur", "status", "token")
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO media_usage ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                tuple(values[c] for c in columns),
            )

    def report(self, month: str | None = None) -> list[tuple]:
        month = month or datetime.now(timezone.utc).strftime("%Y-%m")
        with self._connect() as conn:
            return conn.execute(
                "SELECT day_utc, profile, user_id, feature, SUM(units), SUM(credits), SUM(cost_eur) "
                "FROM media_usage WHERE month_utc=? GROUP BY day_utc, profile, user_id, feature "
                "ORDER BY day_utc, profile, user_id, feature", (month,),
            ).fetchall()


def record_usage(**values: Any) -> None:
    MediaBudget(values.pop("ledger_path", None), values.pop("monthly_eur", 150)).record_usage(**values)


def month_spend_eur(month: str | None = None, *, ledger_path=None) -> float:
    return MediaBudget(ledger_path).month_spend_eur(month)


def budget_allows(estimated_eur: float, *, ledger_path=None, monthly_eur: float = 150) -> bool:
    return MediaBudget(ledger_path, monthly_eur).budget_allows(estimated_eur)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", nargs="?")
    parser.add_argument("--month")
    args = parser.parse_args()
    for row in MediaBudget().report(args.month):
        print("\t".join("" if v is None else str(v) for v in row))


if __name__ == "__main__":
    main()
