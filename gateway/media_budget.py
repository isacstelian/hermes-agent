"""Shared SQLite ledger for billable media generation."""
from __future__ import annotations
import argparse, os, sqlite3, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from hermes_constants import get_hermes_home

_SCHEMA = """CREATE TABLE IF NOT EXISTS media_usage (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts_utc TEXT NOT NULL, day_utc TEXT NOT NULL, month_utc TEXT NOT NULL,
  profile TEXT NOT NULL, platform TEXT NOT NULL, chat_id TEXT,
  user_id TEXT, feature TEXT NOT NULL, provider TEXT, model TEXT,
  units REAL NOT NULL DEFAULT 0, credits REAL NOT NULL DEFAULT 0,
  cost_eur REAL NOT NULL DEFAULT 0, status TEXT NOT NULL, token TEXT,
  updated_utc TEXT
)"""

def _default_path() -> Path:
    home = get_hermes_home().resolve()
    return (home.parent.parent if home.parent.name == "profiles" else home) / "shared" / "media-usage.sqlite"

def _now(): return datetime.now(timezone.utc)
def _stamp(value): return value.strftime("%Y-%m-%dT%H:%M:%SZ")
def _profile_name():
    try:
        from hermes_cli.profiles import get_active_profile_name
        return get_active_profile_name()
    except Exception:
        return "default"

class MediaBudget:
    def __init__(self, path=None, monthly_eur=150.0):
        self.path = Path(path).expanduser() if path else _default_path()
        self.monthly_eur = float(monthly_eur)
        parent_missing = not self.path.parent.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if parent_missing:
            try: os.chmod(self.path.parent, 0o700)
            except OSError: pass
        self._init_db()

    def _connect(self):
        for attempt in range(4):
            conn = sqlite3.connect(str(self.path), timeout=30.0)
            try:
                conn.execute("PRAGMA busy_timeout=30000")
                conn.execute("PRAGMA journal_mode=WAL")
                return conn
            except sqlite3.OperationalError:
                conn.close()
                if attempt == 3: raise
                time.sleep(0.05 * (attempt + 1))
        raise RuntimeError("unreachable")

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(_SCHEMA)
            conn.execute("CREATE INDEX IF NOT EXISTS media_usage_month ON media_usage(month_utc, status)")

    @staticmethod
    def _month(month=None): return month or _now().strftime("%Y-%m")

    def month_spend_eur(self, month=None):
        month = self._month(month); cutoff = _stamp(_now() - timedelta(minutes=15))
        with self._connect() as conn:
            row = conn.execute("SELECT COALESCE(SUM(cost_eur),0) FROM media_usage WHERE month_utc=? AND status != 'refused_budget' AND NOT (status='pending' AND ts_utc < ?)", (month, cutoff)).fetchone()
        return float(row[0] or 0)

    def budget_allows(self, estimated_eur):
        return self.month_spend_eur() + max(0.0, float(estimated_eur)) <= self.monthly_eur

    def reserve(self, *, estimated_eur, max_units=None, **values):
        """Insert a pending row unless the month's euros, or ``max_units`` of this feature, would run out.

        ``max_units`` caps the month's units of the row's feature (images already paid
        for by a subscription cost 0 € but still count); both checks share one transaction.
        """
        now = _now(); estimated = max(0.0, float(estimated_eur))
        row = {"ts_utc": _stamp(now), "day_utc": now.strftime("%Y-%m-%d"), "month_utc": now.strftime("%Y-%m"), "profile": _profile_name(), "platform": "", "chat_id": None, "user_id": None, "feature": "audio", "provider": None, "model": None, "units": 0, "credits": 0, "cost_eur": estimated, "status": "pending", "token": None, "updated_utc": None, **values}
        row["cost_eur"] = estimated
        columns = tuple(row)
        stale = _stamp(now - timedelta(minutes=15))
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            spent = conn.execute("SELECT COALESCE(SUM(cost_eur),0) FROM media_usage WHERE month_utc=? AND status != 'refused_budget' AND NOT (status='pending' AND ts_utc < ?)", (row["month_utc"], stale)).fetchone()[0]
            over_units = False
            if max_units is not None:
                used = conn.execute("SELECT COALESCE(SUM(units),0) FROM media_usage WHERE month_utc=? AND feature=? AND status != 'refused_budget' AND NOT (status='pending' AND ts_utc < ?)", (row["month_utc"], row["feature"], stale)).fetchone()[0]
                over_units = float(used or 0) + float(row["units"] or 0) > float(max_units)
            if over_units or float(spent or 0) + estimated > self.monthly_eur:
                row["status"], row["cost_eur"] = "refused_budget", 0
                allowed = False
            else:
                allowed = True
            cur = conn.execute(f"INSERT INTO media_usage ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})", tuple(row[c] for c in columns))
            return allowed, int(cur.lastrowid)

    def update(self, row_id, **values):
        values.setdefault("updated_utc", _stamp(_now()))
        with self._connect() as conn:
            conn.execute(f"UPDATE media_usage SET {', '.join(f'{k}=?' for k in values)} WHERE id=?", (*values.values(), row_id))

    def record_usage(self, **values):
        now = _now()
        row = {"ts_utc": _stamp(now), "day_utc": now.strftime("%Y-%m-%d"), "month_utc": now.strftime("%Y-%m"), "profile": _profile_name(), "platform": "", "chat_id": None, "user_id": None, "feature": "audio", "provider": None, "model": None, "units": 0, "credits": 0, "cost_eur": 0, "status": "ok", "token": None, "updated_utc": None, **values}
        columns = tuple(row)
        with self._connect() as conn:
            cur = conn.execute(f"INSERT INTO media_usage ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})", tuple(row[c] for c in columns))
            return int(cur.lastrowid)

    def report(self, month=None):
        month = self._month(month); cutoff = _stamp(_now() - timedelta(minutes=15))
        with self._connect() as conn:
            return conn.execute("SELECT day_utc, profile, user_id, feature, SUM(units), SUM(credits), SUM(cost_eur) FROM media_usage WHERE month_utc=? AND status != 'refused_budget' AND NOT (status='pending' AND ts_utc < ?) GROUP BY day_utc, profile, user_id, feature ORDER BY day_utc, profile, user_id, feature", (month, cutoff)).fetchall()

def record_usage(**values): return MediaBudget(values.pop("ledger_path", None), values.pop("monthly_eur", 150)).record_usage(**values)
def month_spend_eur(month=None, *, ledger_path=None): return MediaBudget(ledger_path).month_spend_eur(month)
def budget_allows(estimated_eur, *, ledger_path=None, monthly_eur=150): return MediaBudget(ledger_path, monthly_eur).budget_allows(estimated_eur)
def _configured_ledger_path():
    try:
        from hermes_cli.config import load_config
        value = ((load_config().get("media_budget") or {}).get("ledger_path") or "").strip()
        if value: return Path(value).expanduser()
    except Exception: pass
    return _default_path()
def main():
    parser = argparse.ArgumentParser(); parser.add_argument("command", nargs="?", default="report"); parser.add_argument("--month"); parser.add_argument("--ledger"); args = parser.parse_args()
    path = Path(args.ledger).expanduser() if args.ledger else _configured_ledger_path()
    if not path.exists(): print(f"Registrul nu există: {path}"); raise SystemExit(1)
    rows = MediaBudget(path).report(args.month)
    print("zi\tprofil\tutilizator\tfuncție\tunități\tcredite\tcost_eur")
    for row in rows: print("\t".join("" if v is None else str(v) for v in row))
    print(f"TOTAL\t\t\t\t{sum(float(r[4] or 0) for r in rows)}\t{sum(float(r[5] or 0) for r in rows)}\t{sum(float(r[6] or 0) for r in rows)}")
if __name__ == "__main__": main()
