import asyncio
import json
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
        assert calls == ["Pregătesc audio-ul…", "Audio-ul e în lucru."]
        await asyncio.gather(*adapter._listen_tasks)

    asyncio.run(run())
    application._raise_system_errors = False


def test_a_tap_queued_during_a_restart_still_generates_and_frees_the_button(tmp_path):
    pytest.importorskip("telegram")
    from telegram.error import BadRequest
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
    generated = []

    async def too_old(text=None, **kwargs):
        raise BadRequest("Query is too old and response timeout expired or query id is invalid")

    async def generate(token, *args, **kwargs):
        generated.append(token)
        adapter._listen_in_progress.pop(token, None)

    adapter._generate_listen_audio = generate
    user = SimpleNamespace(id=5, first_name="Test")
    chat = SimpleNamespace(id=42, type="private")
    message = SimpleNamespace(message_id=9, chat_id=42, chat=chat, message_thread_id=7)
    query = SimpleNamespace(from_user=user, message=message, data="la:abc")
    query.answer = too_old
    update = SimpleNamespace(callback_query=query)

    async def run():
        await adapter._handle_callback_query(update, None)
        await asyncio.gather(*adapter._listen_tasks)

    asyncio.run(run())
    application._raise_system_errors = False
    assert generated == ["abc"]
    assert "abc" not in adapter._listen_in_progress


def test_generation_reserves_budget_and_uses_fallback(tmp_path, monkeypatch):
    from gateway.listen_button import ListenButtonStore
    from gateway.platforms.base import SendResult
    from plugins.platforms.telegram.adapter import TelegramAdapter

    ledger = tmp_path / "usage.sqlite"
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {
        "tts": {"provider": "elevenlabs", "listen_button": {"fallback_provider": "edge"}},
        "media_budget": {"ledger_path": str(ledger), "monthly_eur": 10, "audio": {"credits_per_char": 1, "eur_per_credit": 1}},
    })
    adapter = object.__new__(TelegramAdapter)
    adapter._hermes_home = tmp_path
    adapter._listen_store = ListenButtonStore(tmp_path / "listen.sqlite")
    adapter._listen_in_progress = {"tok": 1}
    adapter._get_listen_store = lambda: adapter._listen_store
    adapter._bot = SimpleNamespace()
    sent = []
    async def send_voice(*args, **kwargs):
        return _send_ok(sent, kwargs.get("reply_to"))
    adapter.send_voice = send_voice
    providers = []

    def fake_tts(*, provider, output_path, **kwargs):
        providers.append(provider)
        if provider == "elevenlabs":
            return json.dumps({"success": False, "error": "provider unavailable"})
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        open(output_path, "wb").write(b"ogg")
        return json.dumps({"success": True, "file_paths": [output_path]})

    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", fake_tts)
    asyncio.run(adapter._generate_listen_audio("tok", {"text": "Salut", "message_id": "9", "thread_id": "7", "telegram_file_id": None}, "42", "5"))
    assert providers == ["elevenlabs", "edge"]
    assert sent == ["9"]


def _send_ok(sent, reply_to):
    sent.append(reply_to)
    return SendResult(success=True, message_id="10", raw_response={"file_id": "fid"})
