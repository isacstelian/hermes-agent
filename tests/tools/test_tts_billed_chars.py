import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest


def _patch_elevenlabs_chunk_generation(monkeypatch, *, failing_chunk=None):
    import tools.tts_tool as tts_tool

    calls = []

    def fake_generate(text, output_path, _config):
        calls.append(text)
        if failing_chunk is not None and len(calls) == failing_chunk:
            raise RuntimeError("429")
        Path(output_path).write_bytes(b"audio")
        return output_path

    monkeypatch.setattr(tts_tool, "_import_elevenlabs", lambda: object())
    monkeypatch.setattr(tts_tool, "_generate_elevenlabs", fake_generate)
    monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: {"provider": "elevenlabs"})
    monkeypatch.setattr(tts_tool, "_split_text_for_tts", lambda _text, _max_len: ["aaaa", "bb"])
    return calls


def test_partial_elevenlabs_generation_reports_billed_chars(tmp_path, monkeypatch):
    from tools.tts_tool import text_to_speech_tool

    calls = _patch_elevenlabs_chunk_generation(monkeypatch, failing_chunk=2)

    result = json.loads(text_to_speech_tool("ignored", str(tmp_path / "audio.mp3")))

    assert result["success"] is False
    assert calls == ["aaaa", "bb"]
    assert result["billed_chars"] == 4


def test_all_generated_chunks_keep_billed_chars_when_packing_fails(tmp_path, monkeypatch):
    from tools.tts_tool import text_to_speech_tool

    _patch_elevenlabs_chunk_generation(monkeypatch)
    monkeypatch.setattr(
        "tools.tts_tool._build_audio_delivery_files",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("packing failed")),
    )

    result = json.loads(text_to_speech_tool("ignored", str(tmp_path / "audio.mp3")))

    assert result["success"] is False
    assert result["billed_chars"] == 6


@pytest.mark.asyncio
async def test_telegram_failed_generation_settles_partial_cost(tmp_path, monkeypatch):
    from gateway.listen_button import ListenButtonStore
    from gateway.media_budget import MediaBudget
    from plugins.platforms.telegram.adapter import TelegramAdapter

    ledger = tmp_path / "usage.sqlite"
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {
        "tts": {"provider": "elevenlabs", "listen_button": {"fallback_provider": "edge"}},
        "media_budget": {
            "ledger_path": str(ledger),
            "monthly_eur": 10,
            "audio": {"credits_per_char": 1, "eur_per_credit": 1},
        },
    })

    adapter = object.__new__(TelegramAdapter)
    adapter._hermes_home = tmp_path
    adapter._listen_store = ListenButtonStore(tmp_path / "listen.sqlite")
    adapter._listen_in_progress = {"tok": 1}
    adapter._get_listen_store = lambda: adapter._listen_store
    adapter._bot = SimpleNamespace()

    async def send_message(*_args, **_kwargs):
        return None

    adapter._bot.send_message = send_message

    def fake_tts(*, provider, **_kwargs):
        if provider == "elevenlabs":
            return json.dumps({
                "success": False,
                "provider": "elevenlabs",
                "error": "429",
                "billed_chars": 4,
            })
        return json.dumps({"success": False, "provider": "edge", "error": "offline"})

    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", fake_tts)

    await adapter._generate_listen_audio(
        "tok",
        {"text": "abcdefgh", "message_id": "9", "thread_id": "7", "telegram_file_id": None},
        "42",
        "5",
    )

    rows = sqlite3.connect(ledger).execute(
        "SELECT status, units, credits, cost_eur FROM media_usage ORDER BY id"
    ).fetchall()
    assert MediaBudget(ledger).month_spend_eur() == 4
    assert rows[0] == ("failed", 4, 4, 4)
    assert rows[1][0] == "failed"
    assert rows[1][3] == 0
