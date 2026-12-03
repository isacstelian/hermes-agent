from pathlib import Path
from tools.terminal_tool_result import _redact_spill_file


def test_spill_handle_is_visible_in_the_active_sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    spill = tmp_path / "cache" / "terminal-output" / "full.txt"
    spill.parent.mkdir(parents=True)
    spill.write_text("retained output")
    result = dict(_redact_spill_file(str(spill), 15, "echo retained output"))
    assert result["full_output_path"] == "/root/.hermes/cache/terminal-output/full.txt"
    assert result["full_output_path"] in result["truncation_note"]
    assert spill.read_text() == "retained output"
