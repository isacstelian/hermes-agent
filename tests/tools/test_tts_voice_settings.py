from unittest.mock import MagicMock, patch


def test_elevenlabs_passes_voice_settings_when_configured(tmp_path):
    from tools import tts_tool

    client = MagicMock()
    client.text_to_speech.convert.return_value = iter([b"audio"])
    settings = {"stability": 0.5, "speed": 1.0}
    with patch.object(tts_tool, "get_env_value", return_value="key"), patch.object(
        tts_tool, "_import_elevenlabs", return_value=MagicMock(return_value=client)
    ):
        tts_tool._generate_elevenlabs(
            "hello", str(tmp_path / "out.mp3"), {"elevenlabs": {"voice_settings": settings}}
        )
    assert client.text_to_speech.convert.call_args.kwargs["voice_settings"] == settings


def test_elevenlabs_omits_voice_settings_when_absent(tmp_path):
    from tools import tts_tool

    client = MagicMock()
    client.text_to_speech.convert.return_value = iter([b"audio"])
    with patch.object(tts_tool, "get_env_value", return_value="key"), patch.object(
        tts_tool, "_import_elevenlabs", return_value=MagicMock(return_value=client)
    ):
        tts_tool._generate_elevenlabs("hello", str(tmp_path / "out.mp3"), {})
    assert "voice_settings" not in client.text_to_speech.convert.call_args.kwargs
