import multiprocessing
import sqlite3
from datetime import datetime, timedelta, timezone

SCHEMA = """CREATE TABLE IF NOT EXISTS media_usage (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts_utc TEXT NOT NULL, day_utc TEXT NOT NULL, month_utc TEXT NOT NULL,
  profile TEXT NOT NULL, platform TEXT NOT NULL, chat_id TEXT,
  user_id TEXT, feature TEXT NOT NULL, provider TEXT, model TEXT,
  units REAL NOT NULL DEFAULT 0, credits REAL NOT NULL DEFAULT 0,
  cost_eur REAL NOT NULL DEFAULT 0, status TEXT NOT NULL, token TEXT,
  updated_utc TEXT
)"""


def _writer(path, gate):
    from gateway.media_budget import MediaBudget
    gate.wait()
    budget = MediaBudget(path, monthly_eur=2)
    budget.reserve(estimated_eur=1, platform="telegram", chat_id="c", feature="audio")


def test_reservation_is_atomic_across_processes(tmp_path):
    path = tmp_path / "usage.sqlite"
    gate = multiprocessing.Event()
    processes = [multiprocessing.Process(target=_writer, args=(path, gate)) for _ in range(4)]
    for process in processes:
        process.start()
    gate.set()
    for process in processes:
        process.join(10)
        assert process.exitcode == 0
    from gateway.media_budget import MediaBudget
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT status, cost_eur FROM media_usage").fetchall()
    assert sum(cost for status, cost in rows if status == "pending") == 2
    assert sum(cost for status, cost in rows if status == "refused_budget") == 0
    assert len(rows) == 4
    assert MediaBudget(path, monthly_eur=2).month_spend_eur() == 2


def test_schema_compatibility_and_spend_rule(tmp_path):
    path = tmp_path / "usage.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute(SCHEMA)
        conn.execute("CREATE INDEX IF NOT EXISTS media_usage_month ON media_usage(month_utc, status)")
        now = datetime.now(timezone.utc)
        month = now.strftime("%Y-%m")
        old = (now - timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ")
        fresh = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        base = (now.strftime("%Y-%m-%d"), month, "p", "telegram", "c", "u", "audio", "edge", None, 1, 0, 0, None)
        for ts, status, cost in [(fresh, "ok", 2), (fresh, "fallback", 3), (fresh, "failed", 4), (fresh, "refused_budget", 99), (fresh, "pending", 5), (old, "pending", 7)]:
            conn.execute(
                "INSERT INTO media_usage(ts_utc,day_utc,month_utc,profile,platform,chat_id,user_id,feature,provider,model,units,credits,cost_eur,status,token) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ts, *base[:11], cost, status, None),
            )
    from gateway.media_budget import MediaBudget
    budget = MediaBudget(path)
    with sqlite3.connect(path) as conn:
        actual = conn.execute("PRAGMA table_info(media_usage)").fetchall()
        assert [row[1] for row in actual] == ["id", "ts_utc", "day_utc", "month_utc", "profile", "platform", "chat_id", "user_id", "feature", "provider", "model", "units", "credits", "cost_eur", "status", "token", "updated_utc"]
    assert budget.month_spend_eur() == 14
