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
