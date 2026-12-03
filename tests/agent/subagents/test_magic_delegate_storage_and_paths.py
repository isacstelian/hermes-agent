import json
import unittest
from unittest.mock import MagicMock, patch
from tests.tools.test_delegate import _make_mock_parent
from agent.subagents.spawn import delegate_task


class TestDelegateStorageFailures(unittest.TestCase):
    def test_batch_keeps_success_when_a_child_hits_a_storage_lock(self):
        from run_agent import AIAgent

        notice = "The turn was stopped because session storage was busy."
        busy = MagicMock()
        busy.run_conversation.return_value = {
            "final_response": notice,
            "error": notice,
            "completed": False,
            "failed": True,
            "turn_exit_reason": "session_persistence_failed",
            "failure_reason": "session_persistence_failed:locked",
        }
        success = MagicMock()
        success.run_conversation.return_value = {
            "final_response": "Found three results.",
            "completed": True,
        }

        with patch("run_agent.AIAgent", side_effect=[busy, success]):
            payload = json.loads(delegate_task(
                tasks=[
                    {"goal": "Summarize the first document"},
                    {"goal": "Summarize the second document"},
                ],
                parent_agent=_make_mock_parent(),
                background=False,
            ))

        first, second = sorted(payload["results"], key=lambda entry: entry["task_index"])
        self.assertEqual(first["status"], "failed")
        self.assertEqual(first["exit_reason"], "session_persistence_failed")
        self.assertFalse(first["truncated"])
        self.assertIsNone(first["summary"])
        self.assertIn("session storage was busy", first["error"])
        self.assertIn("retry the failed task on its own", first["error"].lower())
        busy.run_conversation.assert_called_once()
        self.assertEqual(second["status"], "completed")
        self.assertEqual(second["summary"], "Found three results.")


def test_sandbox_dispatch_transcripts(tmp_path, monkeypatch):
    from pathlib import Path
    from agent.subagents import spawn
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(spawn, "_build_child_agent", lambda **kw: MagicMock())
    monkeypatch.setattr(spawn, "_run_single_child", lambda **kw: {
        "task_index": kw["task_index"], "status": "completed", "summary": "done",
        "api_calls": 0, "duration_seconds": 0, "exit_reason": "completed",
    })
    for backend in ("local", "docker"):
        monkeypatch.setenv("TERMINAL_ENV", backend)
        result = json.loads(spawn.delegate_task(goal="Inspect fixture", parent_agent=_make_mock_parent()))
        paths = result["live_transcripts"]
        assert paths
        for path in paths:
            if backend == "docker":
                assert path.startswith("/root/.hermes/cache/delegation/live/")
                host_path = tmp_path / "cache/delegation/live" / Path(path).parent.name / Path(path).name
            else:
                host_path = Path(path)
            assert host_path.is_file()
        assert result["results"][0]["live_transcript"] == paths[0]

