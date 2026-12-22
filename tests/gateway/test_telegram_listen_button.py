import asyncio
from types import SimpleNamespace

import pytest


def test_callback_tasks_are_tracked_and_second_tap_gets_busy_toast(tmp_path, monkeypatch):
    telegram = pytest.importorskip("telegram")
    from telegram import Application
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from gateway.listen_button import ListenButtonStore

    application = Application.builder().token("123456:TESTTOKEN").build()
    adapter = object.__new__(TelegramAdapter)
    adapter._app = application
    adapter._bot = object()
    adapter._hermes_home = tmp_path
    adapter._listen_store = ListenButtonStore(tmp_path / "listen.sqlite")
    adapter._listen_tasks = set()
    adapter._listen_in_progress = {}
    adapter._listen_button_enabled = lambda: True
    adapter._telegram_auto_allow_groups_from_trusted_adders = lambda: False
    adapter._is_callback_user_authorized = lambda *args, **kwargs: True

    row = {"token": "abc", "chat_id": "42", "thread_id": "7", "message_id": "9", "text": "Salut", "telegram_file_id": None}
    adapter._listen_store.get = lambda token: row
    calls = []

    async def answer(text=None, **kwargs):
        calls.append(text)

    async def generate(*args, **kwargs):
        await asyncio.sleep(0.05)

    adapter._generate_listen_audio = generate
    user = SimpleNamespace(id=5, first_name="Test")
    chat = SimpleNamespace(id=42, type="private")
    message = SimpleNamespace(message_id=9, chat_id=42, chat=chat, message_thread_id=7)
    query = SimpleNamespace(from_user=user, message=message, data="la:abc")
    query.answer = answer
    update = SimpleNamespace(callback_query=query)

    async def run():
        await adapter._handle_callback_query(update, None)
        await adapter._handle_callback_query(update, None)
        await asyncio.sleep(0.01)
        assert calls == ["Pregătesc audio…", "Audio-ul e în lucru"]
        await asyncio.gather(*adapter._listen_tasks)

    asyncio.run(run())
    application._raise_system_errors = False
