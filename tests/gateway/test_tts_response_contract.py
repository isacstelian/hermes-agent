"""The audio sent for a reply must be synthesized from that reply's text."""

from __future__ import annotations

import json

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageEvent, MessageType
from gateway.run import (
    GatewayRunner,
    _collect_auto_append_media_tags,
    _strip_mismatched_tts_media,
)
from gateway.session import SessionSource


def _runner() -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner._voice_mode = {"telegram:chat-1": "all"}
    runner.adapters = {}
    return runner


def _event() -> MessageEvent:
    return MessageEvent(
        source=SessionSource(
            platform=Platform.TELEGRAM,
            chat_id="chat-1",
            user_id="tester",
            chat_type="dm",
        ),
        text="request",
        message_type=MessageType.TEXT,
    )


def _tts_call(text: str, name: str = "text_to_speech") -> dict:
    return {
        "role": "assistant",
        "tool_calls": [{
            "id": "tts-1",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps({"text": text}),
            },
        }],
    }


@pytest.mark.parametrize("name", ["text_to_speech", "text_to_speech_tool"])
def test_stale_tts_call_does_not_suppress_audio_for_the_final_reply(name):
    runner = _runner()
    event = _event()

    should_send = runner._should_send_voice_reply(
        event,
        "Răspunsul final pentru această tură.",
        [_tts_call("Răspunsul anterior pentru această tură.", name=name)],
    )

    assert should_send is True


def test_matching_tts_call_keeps_the_existing_deduplication():
    runner = _runner()
    event = _event()
    response = "Răspunsul final pentru această tură."

    assert runner._should_send_voice_reply(event, response, [_tts_call(response)]) is False


def test_mismatched_tts_media_is_not_auto_appended():
    messages = [
        _tts_call("Răspunsul anterior pentru această tură."),
        {
            "role": "tool",
            "tool_call_id": "tts-1",
            "content": "[[audio_as_voice]]\nMEDIA:/tmp/raspuns-anterior.ogg",
        },
    ]

    tags, voice = _collect_auto_append_media_tags(
        messages,
        expected_response="Răspunsul final pentru această tură.",
    )

    assert tags == []
    assert voice is False


def test_matching_tts_media_is_still_auto_appended():
    response = "Răspunsul final pentru această tură."
    messages = [
        _tts_call(response),
        {
            "role": "tool",
            "tool_call_id": "tts-1",
            "content": "[[audio_as_voice]]\nMEDIA:/tmp/raspuns-final.ogg",
        },
    ]

    tags, voice = _collect_auto_append_media_tags(
        messages,
        expected_response=response,
    )

    assert tags == ["MEDIA:/tmp/raspuns-final.ogg"]
    assert voice is True


def test_auto_appended_real_tts_media_survives_contract_and_voice_dedup():
    response = "Răspunsul final pentru această tură."
    media_path = "/tmp/raspuns-final.ogg"
    messages = [
        _tts_call(response),
        {
            "role": "tool",
            "tool_call_id": "tts-1",
            "content": json.dumps({
                "success": True,
                "media_tag": f"[[audio_as_voice]]\nMEDIA:{media_path}",
            }),
        },
    ]

    tags, voice = _collect_auto_append_media_tags(
        messages,
        expected_response=response,
    )
    assert tags == [f"MEDIA:{media_path}"]
    assert voice is True

    auto_appended = response + "\n[[audio_as_voice]]\n" + tags[0]
    cleaned = _strip_mismatched_tts_media(auto_appended, messages)

    assert cleaned == auto_appended
    assert _runner()._should_send_voice_reply(_event(), cleaned, messages) is False


def test_mismatched_tts_media_is_removed_from_the_visible_reply():
    messages = [
        _tts_call("Răspunsul anterior pentru această tură."),
        {
            "role": "tool",
            "tool_call_id": "tts-1",
            "content": "[[audio_as_voice]]\nMEDIA:/tmp/raspuns-anterior.ogg",
        },
    ]

    cleaned = _strip_mismatched_tts_media(
        "Răspunsul final.\n[[audio_as_voice]]\nMEDIA:/tmp/raspuns-anterior.ogg",
        messages,
    )

    assert cleaned == "Răspunsul final."
