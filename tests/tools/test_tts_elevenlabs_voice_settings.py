from unittest.mock import MagicMock, patch

from tools import tts_tool


def test_elevenlabs_forwards_voice_settings(tmp_path):
    client = MagicMock()
    client.text_to_speech.convert.return_value = iter([b"audio"])
    settings = {"stability": 0.5, "speed": 1.0}
    with patch.object(tts_tool, "_import_elevenlabs", return_value=MagicMock(return_value=client)), \
         patch("hermes_cli.config.get_env_value", return_value="key"):
        tts_tool._generate_elevenlabs("hi", str(tmp_path / "x.mp3"), {"elevenlabs": {"voice_settings": settings}})
    assert client.text_to_speech.convert.call_args.kwargs["voice_settings"] == settings


def test_elevenlabs_omits_voice_settings_when_absent(tmp_path):
    client = MagicMock()
    client.text_to_speech.convert.return_value = iter([b"audio"])
    with patch.object(tts_tool, "_import_elevenlabs", return_value=MagicMock(return_value=client)), \
         patch("hermes_cli.config.get_env_value", return_value="key"):
        tts_tool._generate_elevenlabs("hi", str(tmp_path / "x.mp3"), {})
    assert "voice_settings" not in client.text_to_speech.convert.call_args.kwargs
