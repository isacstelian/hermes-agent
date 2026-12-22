"""Billed ElevenLabs characters reach the shared ledger, and listen claims expire by claim time.

ElevenLabs is never called: the generator is replaced. The ledger and the
listen-button store are real SQLite files under ``tmp_path``.
"""

import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.listen_button import ListenButtonStore


def _patch_elevenlabs(monkeypatch, *, failing_chunk=None):
    import tools.tts_tool as tts_tool

    calls = []

    def fake_generate(text, output_path, _config):
        calls.append(text)
        if failing_chunk is not None and len(calls) == failing_chunk:
            raise RuntimeError("429 too many requests")
        Path(output_path).write_bytes(b"audio")
        return output_path

    monkeypatch.setattr(tts_tool, "_import_elevenlabs", lambda: object())
    monkeypatch.setattr(tts_tool, "_generate_elevenlabs", fake_generate)
    monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: {"provider": "elevenlabs"})
    monkeypatch.setattr(tts_tool, "_split_text_for_tts", lambda _text, _max_len: ["aaaa", "bb"])
    return calls


def test_a_partly_generated_text_reports_the_billed_chunks(tmp_path, monkeypatch):
    from tools.tts_tool import text_to_speech_tool

    calls = _patch_elevenlabs(monkeypatch, failing_chunk=2)
    result = json.loads(text_to_speech_tool("ignored", str(tmp_path / "audio.mp3")))
    assert calls == ["aaaa", "bb"]
    assert result["success"] is False
    assert result["billed_chars"] == 4


def test_all_chunks_generated_then_packing_fails_bills_them_all(tmp_path, monkeypatch):
    from tools.tts_tool import text_to_speech_tool

    _patch_elevenlabs(monkeypatch)
    monkeypatch.setattr(
        "tools.tts_tool._build_audio_delivery_files",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("packing failed")),
    )
    result = json.loads(text_to_speech_tool("ignored", str(tmp_path / "audio.mp3")))
    assert result["success"] is False
    assert result["billed_chars"] == 6


def _listen_adapter(tmp_path, monkeypatch, *, tts_results):
    """Adapter whose primary and fallback TTS return the given envelopes in order."""
    ledger = tmp_path / "usage.sqlite"
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._bot = AsyncMock()
    adapter._listen_button_store = ListenButtonStore(tmp_path / "listen.sqlite")
    adapter._listen_button_config = lambda: {"enabled": True, "fallback_provider": "edge"}
    adapter._tts_config = lambda: {"provider": "elevenlabs"}
    adapter._media_budget_config = lambda: (ledger, 10.0, 1.0, 1.0)  # 1 € per character
    adapter.send = AsyncMock(return_value=SendResult(success=True))
    adapter.send_voice = AsyncMock(return_value=SendResult(success=True, raw_response={"file_id": "F"}))
    results = list(tts_results)

    def primary(**_kwargs):
        return json.dumps(results.pop(0))

    def fallback(_text, **_kwargs):
        return json.dumps(results.pop(0))

    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", primary)
    monkeypatch.setattr("tools.tts_tool.text_to_speech_with_provider", fallback)
    token = adapter._listen_store().create("123", None, "77", "aaaabb")
    return adapter, ledger, token


def _rows(ledger):
    conn = sqlite3.connect(ledger)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM media_usage ORDER BY id")]
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_a_partial_elevenlabs_failure_is_charged_in_the_ledger(tmp_path, monkeypatch):
    from gateway.media_budget import month_spend_eur

    adapter, ledger, token = _listen_adapter(tmp_path, monkeypatch, tts_results=[
        {"success": False, "provider": "elevenlabs", "error": "chunk 2: 429", "billed_chars": 4},
        {"success": False, "provider": "edge", "error": "edge down", "billed_chars": 0},
    ])
    await adapter._generate_listen_audio(token, "123", None, "77", "aaaabb", "9", None)
    primary = _rows(ledger)[0]
    assert primary["status"] == "failed"
    assert primary["cost_eur"] == pytest.approx(4.0)
    assert month_spend_eur(ledger) == pytest.approx(4.0)
    assert adapter.send.await_args.args[1] == (
        "Nu am putut genera audio-ul acum. Apasă din nou pe „Ascultă” puțin mai târziu.")


@pytest.mark.asyncio
async def test_the_cap_message_says_when_audio_comes_back(tmp_path, monkeypatch):
    adapter, ledger, token = _listen_adapter(tmp_path, monkeypatch, tts_results=[])
    adapter._media_budget_config = lambda: (ledger, 0.0, 1.0, 1.0)
    await adapter._generate_listen_audio(token, "123", None, "77", "aaaabb", "9", None)
    assert adapter.send.await_args.args[1] == (
        "S-a atins plafonul lunar pentru audio. Poți încerca din nou de luna viitoare.")
    assert [row["status"] for row in _rows(ledger)] == ["refused_budget"]


@pytest.mark.asyncio
async def test_a_later_exception_does_not_erase_the_billed_cost(tmp_path, monkeypatch):
    import gateway.media_budget as media_budget

    adapter, ledger, token = _listen_adapter(tmp_path, monkeypatch, tts_results=[
        {"success": False, "provider": "elevenlabs", "error": "chunk 2: 429", "billed_chars": 4},
    ])
    real_reserve = media_budget.reserve_usage
    reservations = []

    def reserve_then_lock(*args, **kwargs):
        reservations.append(kwargs.get("provider"))
        if len(reservations) == 2:  # the Edge fallback's reservation
            raise sqlite3.OperationalError("database is locked")
        return real_reserve(*args, **kwargs)

    monkeypatch.setattr(media_budget, "reserve_usage", reserve_then_lock)
    await adapter._generate_listen_audio(token, "123", None, "77", "aaaabb", "9", None)
    primary = _rows(ledger)[0]
    assert primary["status"] == "failed"
    assert primary["cost_eur"] == pytest.approx(4.0)


@pytest.mark.asyncio
async def test_a_locked_ledger_update_does_not_stop_the_voice(tmp_path, monkeypatch):
    import gateway.media_budget as media_budget

    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"audio")
    adapter, ledger, token = _listen_adapter(tmp_path, monkeypatch, tts_results=[
        {"success": True, "provider": "elevenlabs", "file_path": str(audio), "billed_chars": 6},
    ])

    def locked(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(media_budget, "update_usage", locked)
    await adapter._generate_listen_audio(token, "123", None, "77", "aaaabb", "9", None)
    adapter.send_voice.assert_awaited_once()
    [row] = _rows(ledger)
    assert row["status"] != "failed"


def _claim_age(path, seconds):
    conn = sqlite3.connect(path)
    conn.execute("UPDATE listen_button SET claimed_at=?", (time.time() - seconds,))
    conn.commit()
    conn.close()


def _in_progress(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("SELECT in_progress FROM listen_button").fetchone()[0]
    finally:
        conn.close()


def test_a_fresh_claim_on_an_old_button_survives_a_restart(tmp_path):
    path = tmp_path / "listen.sqlite"
    store = ListenButtonStore(path)
    token = store.create("123", None, "77", "Salut")
    conn = sqlite3.connect(path)
    conn.execute("UPDATE listen_button SET created_at=?", (time.time() - 11 * 60,))
    conn.commit()
    conn.close()
    assert store.claim(token)
    ListenButtonStore(path)  # a restart opens the store again
    assert _in_progress(path) == 1
    assert not ListenButtonStore(path).claim(token)  # no second paid generation


def test_a_claim_older_than_ten_minutes_is_released_on_restart(tmp_path):
    path = tmp_path / "listen.sqlite"
    store = ListenButtonStore(path)
    token = store.create("123", None, "77", "Salut")
    assert store.claim(token)
    _claim_age(path, 11 * 60)
    ListenButtonStore(path)
    assert _in_progress(path) == 0


def test_a_store_without_claimed_at_is_migrated(tmp_path):
    path = tmp_path / "listen.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE listen_button (token TEXT PRIMARY KEY, chat_id TEXT NOT NULL, thread_id TEXT, "
        "message_id TEXT, text TEXT NOT NULL, created_at REAL NOT NULL, telegram_file_id TEXT, "
        "in_progress INTEGER NOT NULL DEFAULT 0)")
    conn.execute(
        "INSERT INTO listen_button VALUES ('old', '123', NULL, '77', 'Salut', ?, NULL, 1)",
        (time.time() - 20 * 60,))
    conn.commit()
    conn.close()
    store = ListenButtonStore(path)
    columns = {r[1] for r in sqlite3.connect(path).execute("PRAGMA table_info(listen_button)")}
    assert "claimed_at" in columns
    assert _in_progress(path) == 0
    assert store.claim("old")
