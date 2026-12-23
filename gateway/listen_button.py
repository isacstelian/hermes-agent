"""Durable state for Telegram's on-demand listen button."""

from __future__ import annotations

import secrets
import sqlite3
import time
from pathlib import Path

from hermes_constants import get_hermes_home


class ListenButtonStore:
    def __init__(self, path=None):
        self.path = Path(path or (get_hermes_home() / "listen_button.sqlite"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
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
                if attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS listen_buttons (
                token TEXT PRIMARY KEY, chat_id TEXT NOT NULL, thread_id TEXT,
                message_id TEXT, user_id TEXT, text TEXT NOT NULL, created_at REAL NOT NULL,
                telegram_file_id TEXT
            )""")
            try:
                conn.execute("ALTER TABLE listen_buttons ADD COLUMN user_id TEXT")
            except sqlite3.OperationalError:
                pass
            conn.execute("DELETE FROM listen_buttons WHERE created_at < ?", (time.time() - 30 * 86400,))

    def create(self, *, chat_id, thread_id, message_id, text, user_id=None):
        self._init_db()
        token = secrets.token_urlsafe(12)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO listen_buttons(token,chat_id,thread_id,message_id,user_id,text,created_at) VALUES(?,?,?,?,?,?,?)",
                (token, str(chat_id), None if thread_id is None else str(thread_id),
                 None if message_id is None else str(message_id), None if user_id is None else str(user_id), text, time.time()),
            )
        return token

    def get(self, token):
        self._init_db()
        with self._connect() as conn:
            row = conn.execute("SELECT token,chat_id,thread_id,message_id,user_id,text,created_at,telegram_file_id FROM listen_buttons WHERE token=?", (token,)).fetchone()
        if not row:
            return None
        return dict(zip(("token", "chat_id", "thread_id", "message_id", "user_id", "text", "created_at", "telegram_file_id"), row))

    def set_message_id(self, token, message_id):
        with self._connect() as conn:
            conn.execute("UPDATE listen_buttons SET message_id=? WHERE token=?", (str(message_id), token))

    def set_file_id(self, token, file_id):
        with self._connect() as conn:
            conn.execute("UPDATE listen_buttons SET telegram_file_id=? WHERE token=?", (None if file_id is None else str(file_id), token))
