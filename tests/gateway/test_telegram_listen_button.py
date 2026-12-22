from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.listen_button import ListenButtonStore


def _adapter(tmp_path):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._bot = AsyncMock()
    adapter._listen_button_store = ListenButtonStore(tmp_path / "listen.sqlite")
    adapter._listen_button_config = lambda: {"enabled": True, "label": "🔊 Ascultă", "fallback_provider": "edge"}
    adapter._is_callback_user_authorized = lambda *a, **k: True
    return adapter


@pytest.mark.asyncio
async def test_cached_file_id_is_reused_without_tts(tmp_path):
    adapter = _adapter(tmp_path)
    token = adapter._listen_store().create("123", None, "77", "Salut")
    adapter._listen_store().set_file_id(token, "FILE-ID")
    query = SimpleNamespace(data=f"la:{token}", message=SimpleNamespace(chat_id="123", chat=SimpleNamespace(type="private"),
                         message_thread_id=None, message_id=77), from_user=SimpleNamespace(id=9, first_name="x"), answer=AsyncMock())
    adapter._handle_listen_callback = adapter._handle_listen_callback
    await adapter._handle_callback_query(SimpleNamespace(callback_query=query), None)
    adapter._bot.send_voice.assert_awaited_once()
    assert adapter._bot.send_voice.await_args.kwargs["voice"] == "FILE-ID"


@pytest.mark.asyncio
async def test_unauthorized_listen_tap_is_refused(tmp_path):
    adapter = _adapter(tmp_path)
    adapter._is_callback_user_authorized = lambda *a, **k: False
    query = SimpleNamespace(data="la:missing", message=SimpleNamespace(chat_id="123", chat=SimpleNamespace(type="private"),
                         message_thread_id=None, message_id=77), from_user=SimpleNamespace(id=9, first_name="x"), answer=AsyncMock())
    await adapter._handle_callback_query(SimpleNamespace(callback_query=query), None)
    assert query.answer.await_count == 1

@pytest.mark.asyncio
async def test_text_send_survives_listen_sqlite_failure(tmp_path):
    adapter = _adapter(tmp_path)
    adapter._listen_prepare_token = lambda *args: (_ for _ in ()).throw(__import__('sqlite3').OperationalError('locked'))
    adapter._bot.send_message.return_value = SimpleNamespace(message_id=88)
    result = await adapter.send("123", "Salut", metadata={"telegram_listen_button": True})
    assert result.success
    adapter._bot.send_message.assert_awaited()
    assert "reply_markup" not in adapter._bot.send_message.await_args.kwargs


def test_claim_can_be_reused_after_failure(tmp_path):
    store = ListenButtonStore(tmp_path / "listen.sqlite")
    token = store.create("123", None, "77", "Salut")
    assert store.claim(token)
    store.release(token)
    assert store.claim(token)


def test_old_listen_rows_are_cleaned(tmp_path):
    import sqlite3, time
    path = tmp_path / "listen.sqlite"
    store = ListenButtonStore(path)
    conn = sqlite3.connect(path)
    conn.execute("UPDATE listen_button SET created_at=?", (time.time() - 31 * 86400,))
    conn.commit()
    conn.close()
    ListenButtonStore(path)
    assert sqlite3.connect(path).execute("SELECT COUNT(*) FROM listen_button").fetchone()[0] == 0
