"""Durable callback records for Telegram's on-demand listen button."""
from __future__ import annotations

import secrets
import sqlite3
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS listen_button (
 token TEXT PRIMARY KEY, chat_id TEXT NOT NULL, thread_id TEXT, message_id TEXT,
 text TEXT NOT NULL, created_at REAL NOT NULL, telegram_file_id TEXT,
 in_progress INTEGER NOT NULL DEFAULT 0, claimed_at REAL
)
"""

class ListenButtonStore:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        conn = self._connect()
        try:
            conn.execute(_SCHEMA)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(listen_button)")}
            if "claimed_at" not in columns:
                try:
                    conn.execute("ALTER TABLE listen_button ADD COLUMN claimed_at REAL")
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise
            conn.execute("UPDATE listen_button SET claimed_at=created_at WHERE in_progress=1 AND claimed_at IS NULL")
            conn.execute("DELETE FROM listen_button WHERE created_at < ?", (time.time() - 30 * 86400,))
            conn.execute(
                "UPDATE listen_button SET in_progress=0, claimed_at=NULL "
                "WHERE in_progress=1 AND claimed_at < ?", (time.time() - 10 * 60,))
            conn.commit()
        finally:
            conn.close()

    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=30.0)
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
        return conn

    def create(self, chat_id: str, thread_id: str | None, message_id: str | None, text: str) -> str:
        conn = self._connect()
        try:
            token = secrets.token_urlsafe(12)
            conn.execute("INSERT INTO listen_button(token,chat_id,thread_id,message_id,text,created_at) VALUES(?,?,?,?,?,?)",
                         (token, str(chat_id), None if thread_id is None else str(thread_id), message_id, text, time.time()))
            conn.commit()
            return token
        finally:
            conn.close()

    def get(self, token: str):
        conn = self._connect()
        try:
            row = conn.execute("SELECT token,chat_id,thread_id,message_id,text,created_at,telegram_file_id,in_progress FROM listen_button WHERE token=?", (token,)).fetchone()
            return row
        finally:
            conn.close()

    def set_message_id(self, token: str, message_id: str) -> None:
        conn = self._connect()
        try:
            conn.execute("UPDATE listen_button SET message_id=? WHERE token=?", (str(message_id), token)); conn.commit()
        finally: conn.close()

    def claim(self, token: str) -> bool:
        conn = self._connect()
        try:
            cur = conn.execute("UPDATE listen_button SET in_progress=1, claimed_at=? WHERE token=? AND in_progress=0",
                               (time.time(), token)); conn.commit()
            return cur.rowcount == 1
        finally: conn.close()

    def release(self, token: str) -> None:
        conn = self._connect()
        try:
            conn.execute("UPDATE listen_button SET in_progress=0, claimed_at=NULL WHERE token=?", (token,)); conn.commit()
        finally: conn.close()

    def set_file_id(self, token: str, file_id: str) -> None:
        conn = self._connect()
        try:
            conn.execute("UPDATE listen_button SET telegram_file_id=?,in_progress=0,claimed_at=NULL WHERE token=?",
                         (str(file_id), token)); conn.commit()
        finally: conn.close()
