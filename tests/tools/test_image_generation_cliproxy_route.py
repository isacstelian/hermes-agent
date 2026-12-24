"""Images through a plugin provider (openai-codex over CLIProxy) under the shared media budget.

The provider is a fake; the ledger is a real SQLite file under ``tmp_path``.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from agent.image_gen_provider import ImageGenProvider


class _FakeProvider(ImageGenProvider):
    def __init__(self, state):
        self._state = state

    @property
    def name(self) -> str:
        return "openai-codex"

    def default_model(self):
        return "gpt-image-2-medium"

    def capabilities(self):
        return {"modalities": ["text", "image"], "max_reference_images": 16}

    def generate(self, prompt, aspect_ratio="landscape", **kwargs):
        self._state["calls"].append({"prompt": prompt, **kwargs})
        if self._state["fail"]:
            return {"success": False, "image": None, "error": "proxy said no", "error_type": "api_error"}
        return {"success": True, "image": "/tmp/img.png", "model": "gpt-image-2-medium",
                "prompt": prompt, "aspect_ratio": aspect_ratio, "provider": "openai-codex"}


@pytest.fixture
def tool(monkeypatch, tmp_path):
    import importlib

    import tools.image_generation_tool as mod
    from agent import image_gen_registry
    from hermes_cli import plugins as plugins_module

    mod = importlib.reload(mod)
    state = {
        "config": {"image_gen": {"provider": "openai-codex"}},
        "calls": [],
        "fail": False,
        "ledger": tmp_path / "shared" / "media-usage.sqlite",
    }
    provider = _FakeProvider(state)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: state["config"])
    monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", lambda force=False: None)
    monkeypatch.setattr(image_gen_registry, "get_provider", lambda name: provider if name == "openai-codex" else None)
    mod._test_state = state
    return mod


def _budget(state, monthly_images=None, **prices):
    image = {"enabled": True, "eur_per_image": {"openai-codex": 0, **prices}}
    if monthly_images is not None:
        image["monthly_images"] = monthly_images
    state["config"]["media_budget"] = {"ledger_path": str(state["ledger"]), "monthly_eur": 150, "image": image}


def _rows(state):
    conn = sqlite3.connect(state["ledger"])
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM media_usage ORDER BY id")]
    finally:
        conn.close()


def _call(mod, **args):
    return json.loads(mod._handle_image_generate({"prompt": "o vază cu bujori", **args}))


def test_without_the_image_budget_the_plugin_runs_and_no_ledger_is_written(tool):
    out = _call(tool)
    assert out["success"] is True
    assert len(tool._test_state["calls"]) == 1
    assert not tool._test_state["ledger"].exists()


def test_a_plugin_image_is_recorded_at_its_configured_price(tool):
    _budget(tool._test_state)
    out = _call(tool)
    assert out["success"] is True
    (row,) = _rows(tool._test_state)
    assert row["feature"] == "image"
    assert row["provider"] == "openai-codex"
    assert row["model"] == "gpt-image-2-medium"
    assert row["status"] == "ok"
    assert row["units"] == 1
    assert row["cost_eur"] == 0
    assert row["platform"] == "cli"


def test_a_provider_specific_model_price_wins_over_the_provider_price(tool):
    _budget(tool._test_state, **{"openai-codex/gpt-image-2-medium": 0.01})
    _call(tool)
    assert _rows(tool._test_state)[0]["cost_eur"] == pytest.approx(0.01)


def test_the_monthly_image_count_refuses_before_the_provider_is_called(tool):
    _budget(tool._test_state, monthly_images=2)
    assert _call(tool)["success"] is True
    assert _call(tool)["success"] is True
    out = _call(tool)
    assert out["success"] is False
    assert out["error_type"] == "budget_refused"
    assert out["error"] == tool.IMAGE_BUDGET_REFUSAL
    assert len(tool._test_state["calls"]) == 2
    assert [r["status"] for r in _rows(tool._test_state)] == ["ok", "ok", "refused_budget"]


def test_a_failed_plugin_image_costs_nothing_and_does_not_use_the_count(tool):
    _budget(tool._test_state, monthly_images=1, **{"openai-codex": 0.02})
    tool._test_state["fail"] = True
    assert _call(tool)["success"] is False
    tool._test_state["fail"] = False
    assert _call(tool)["success"] is True
    rows = _rows(tool._test_state)
    assert [(r["status"], r["units"], r["cost_eur"]) for r in rows] == [("failed", 0, 0), ("ok", 1, 0.02)]


def test_generated_faces_only_refuses_a_source_photo_before_any_provider(tool):
    tool._test_state["config"]["image_gen"]["generated_faces_only"] = True
    _budget(tool._test_state)
    out = _call(tool, image_url="https://example.com/colega.jpg")
    assert out["success"] is False
    assert out["error_type"] == "source_images_disabled"
    assert out["error"] == tool.GENERATED_FACES_ONLY_REFUSAL
    out = _call(tool, reference_image_urls=["https://example.com/a.jpg"])
    assert out["error_type"] == "source_images_disabled"
    assert tool._test_state["calls"] == []
    assert not tool._test_state["ledger"].exists()


def test_generated_faces_only_still_draws_from_text(tool):
    tool._test_state["config"]["image_gen"]["generated_faces_only"] = True
    assert _call(tool)["success"] is True


def test_generated_faces_only_makes_the_schema_text_only_and_says_why(tool):
    tool._test_state["config"]["image_gen"]["generated_faces_only"] = True
    caps = tool._active_image_capabilities()
    assert caps["modalities"] == ["text"]
    assert caps["max_reference_images"] == 0
    description = tool._build_dynamic_image_schema()["description"]
    assert "text-to-image only" in description
    assert tool.GENERATED_FACES_ONLY_NOTE in description
    assert "image-to-image / editing (pass image_url)" not in description


def test_without_the_flag_the_schema_keeps_the_provider_capabilities(tool):
    caps = tool._active_image_capabilities()
    assert caps["modalities"] == ["text", "image"]
    assert caps["max_reference_images"] == 16
    assert tool.GENERATED_FACES_ONLY_NOTE not in tool._build_dynamic_image_schema()["description"]
