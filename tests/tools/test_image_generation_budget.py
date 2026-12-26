"""GPT Image 2.6 / Nano Banana 3 on fal, and the shared media budget for images.

fal is never called: ``_submit_fal_request`` is replaced by a recorder.
The ledger is a real SQLite file under ``tmp_path``.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

FLARE = "openai/gpt-image-2.6/flare/text-to-image"
SUNBURST = "openai/gpt-image-2.6/sunburst/text-to-image"
NB3 = "google/nano-banana-3"


class _Handler:
    def __init__(self, result=None, error=None):
        self._result, self._error = result, error

    def get(self):
        if self._error is not None:
            raise self._error
        return self._result


@pytest.fixture
def tool(monkeypatch, tmp_path):
    import importlib

    import tools.image_generation_tool as mod

    mod = importlib.reload(mod)
    state = {
        "config": {"image_gen": {"provider": "fal", "model": FLARE}},
        "calls": [],
        "result": {"images": [{"url": "https://fal.example/1.png", "width": 1024, "height": 768}]},
        "error": None,
        "ledger": tmp_path / "shared" / "media-usage.sqlite",
    }

    def fake_load_config():
        return state["config"]

    def fake_submit(endpoint, arguments):
        state["calls"].append((endpoint, dict(arguments)))
        return _Handler(state["result"], state["error"])

    monkeypatch.setattr("hermes_cli.config.load_config", fake_load_config)
    monkeypatch.setattr(mod, "fal_key_is_configured", lambda: True)
    monkeypatch.setattr(mod, "_resolve_managed_fal_gateway", lambda: None)
    monkeypatch.setattr(mod, "_submit_fal_request", fake_submit)
    monkeypatch.setattr(mod, "_wait_fal_result", lambda handler, **_: handler.get())
    monkeypatch.delenv("FAL_IMAGE_MODEL", raising=False)
    mod._test_state = state
    return mod


def _budget(state, monthly_eur=150, **image):
    state["config"]["media_budget"] = {
        "ledger_path": str(state["ledger"]),
        "monthly_eur": monthly_eur,
        "image": {"enabled": True, **image},
    }


def _rows(state):
    conn = sqlite3.connect(state["ledger"])
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM media_usage ORDER BY id")]
    finally:
        conn.close()


@pytest.mark.parametrize("model_id", [FLARE, SUNBURST])
def test_gpt_image_26_goes_to_its_endpoint_with_medium_quality(tool, model_id):
    tool._test_state["config"]["image_gen"]["model"] = model_id
    out = json.loads(tool.image_generate_tool(prompt="o vază cu bujori"))
    assert out["success"] is True
    endpoint, args = tool._test_state["calls"][0]
    assert endpoint == model_id
    assert args["quality"] == "medium"
    assert args["image_size"] == "landscape_4_3"
    assert args["num_images"] == 1


def test_nano_banana_3_goes_to_its_endpoint_without_quality(tool):
    tool._test_state["config"]["image_gen"]["model"] = NB3
    out = json.loads(tool.image_generate_tool(prompt="o vază cu bujori", aspect_ratio="square"))
    assert out["success"] is True
    endpoint, args = tool._test_state["calls"][0]
    assert endpoint == NB3
    assert "quality" not in args
    assert args["aspect_ratio"] == "1:1"
    assert args["resolution"] == "1K"


def test_configured_quality_overrides_the_default_only_where_supported(tool):
    tool._test_state["config"]["image_gen"]["fal"] = {"quality": "high"}
    tool.image_generate_tool(prompt="x")
    assert tool._test_state["calls"][0][1]["quality"] == "high"
    tool._test_state["config"]["image_gen"]["model"] = NB3
    tool.image_generate_tool(prompt="x")
    assert "quality" not in tool._test_state["calls"][1][1]


@pytest.mark.parametrize("model_id,edit", [
    (FLARE, "openai/gpt-image-2.6/flare/edit"),
    (SUNBURST, "openai/gpt-image-2.6/sunburst/edit"),
    (NB3, "google/nano-banana-3/edit"),
])
def test_edit_with_a_source_image_goes_to_the_edit_endpoint(tool, model_id, edit):
    tool._test_state["config"]["image_gen"]["model"] = model_id
    out = json.loads(tool.image_generate_tool(prompt="fă fundalul alb", image_url="https://src.example/a.png"))
    assert out["success"] is True
    endpoint, args = tool._test_state["calls"][0]
    assert endpoint == edit
    assert args["image_urls"] == ["https://src.example/a.png"]


def test_unknown_model_is_a_clear_error_not_another_model(tool, caplog):
    tool._test_state["config"]["image_gen"]["model"] = "openai/gpt-image-9"
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is False
    assert out["error"] == "unknown image model 'openai/gpt-image-9'"
    assert tool._test_state["calls"] == []
    assert any("Unknown image model" in r.getMessage() for r in caplog.records)


def test_without_the_image_budget_no_ledger_is_written(tool):
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is True
    assert not tool._test_state["ledger"].exists()


def test_a_generated_image_is_recorded_with_its_price_and_who_asked(tool):
    from gateway.session_context import clear_session_vars, set_session_vars

    _budget(tool._test_state)
    tokens = set_session_vars(platform="telegram", chat_id="-100123", user_id="681553704")
    try:
        out = json.loads(tool.image_generate_tool(prompt="x"))
    finally:
        clear_session_vars(tokens)
    assert out["success"] is True
    [row] = _rows(tool._test_state)
    assert row["feature"] == "image"
    assert row["provider"] == "fal"
    assert row["model"] == FLARE
    assert row["status"] == "ok"
    assert row["units"] == 1
    assert row["cost_eur"] == pytest.approx(0.045)
    assert (row["platform"], row["chat_id"], row["user_id"]) == ("telegram", "-100123", "681553704")


def test_an_edit_is_recorded_under_the_edit_endpoint_at_the_model_price(tool):
    _budget(tool._test_state, eur_per_image={SUNBURST: 0.07})
    tool._test_state["config"]["image_gen"]["model"] = SUNBURST
    tool.image_generate_tool(prompt="x", image_url="https://src.example/a.png")
    [row] = _rows(tool._test_state)
    assert row["model"] == "openai/gpt-image-2.6/sunburst/edit"
    assert row["cost_eur"] == pytest.approx(0.07)


def test_without_a_session_the_row_says_cli(tool):
    _budget(tool._test_state)
    tool.image_generate_tool(prompt="x")
    [row] = _rows(tool._test_state)
    assert row["platform"] == "cli"
    assert row["user_id"] is None


def test_the_reached_cap_refuses_before_fal_is_called(tool):
    _budget(tool._test_state, monthly_eur=0.01)
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is False
    assert out["error"] == "S-a atins plafonul lunar pentru poze. Poți încerca din nou de luna viitoare."
    assert tool._test_state["calls"] == []
    [row] = _rows(tool._test_state)
    assert row["status"] == "refused_budget"
    assert row["cost_eur"] == 0


def test_the_cap_counts_earlier_images(tool):
    _budget(tool._test_state, monthly_eur=0.05)
    first = json.loads(tool.image_generate_tool(prompt="x"))
    second = json.loads(tool.image_generate_tool(prompt="y"))
    assert first["success"] is True
    assert second["success"] is False
    assert len(tool._test_state["calls"]) == 1
    assert [r["status"] for r in _rows(tool._test_state)] == ["ok", "refused_budget"]


class _HttpError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def test_a_job_fal_refused_is_recorded_as_failed_with_no_cost(tool):
    _budget(tool._test_state)
    tool._test_state["error"] = _HttpError(422)
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is False
    [row] = _rows(tool._test_state)
    assert row["status"] == "failed"
    assert row["cost_eur"] == 0


@pytest.mark.parametrize("error", [
    _HttpError(502), _HttpError(429), _HttpError(403), ConnectionError("network down"), TimeoutError(),
])
def test_a_job_fal_accepted_but_we_could_not_read_keeps_its_cost(tool, error):
    _budget(tool._test_state)
    tool._test_state["error"] = error
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is False
    [row] = _rows(tool._test_state)
    assert row["status"] == "failed"
    assert row["units"] == 1
    assert row["cost_eur"] == pytest.approx(0.045)


def test_a_failed_submit_costs_nothing(tool, monkeypatch):
    _budget(tool._test_state)

    def refused(endpoint, arguments):
        raise ConnectionError("fal unreachable")

    monkeypatch.setattr(tool, "_submit_fal_request", refused)
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is False
    [row] = _rows(tool._test_state)
    assert row["status"] == "failed"
    assert row["cost_eur"] == 0


def test_several_images_are_charged_each(tool):
    _budget(tool._test_state)
    tool._test_state["result"] = {"images": [
        {"url": "https://fal.example/1.png"}, {"url": "https://fal.example/2.png"},
    ]}
    out = json.loads(tool.image_generate_tool(prompt="x", num_images=2))
    assert out["success"] is True
    assert tool._test_state["calls"][0][1]["num_images"] == 2
    [row] = _rows(tool._test_state)
    assert row["units"] == 2
    assert row["cost_eur"] == pytest.approx(0.09)


def test_the_reservation_prices_every_requested_image(tool):
    _budget(tool._test_state, monthly_eur=0.1)
    assert json.loads(tool.image_generate_tool(prompt="x"))["success"] is True  # 0.045 spent
    # Two more images cost 0.09 (0.135 in all, over 0.1); priced as one (0.09 in all) they would pass.
    out = json.loads(tool.image_generate_tool(prompt="x", num_images=2))
    assert out["error_type"] == "budget_refused"
    assert len(tool._test_state["calls"]) == 1


def test_a_ledger_that_cannot_be_updated_still_delivers_the_image(tool, monkeypatch):
    from gateway import media_budget

    _budget(tool._test_state)

    def locked(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(media_budget, "update_usage", locked)
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is True
    assert out["image"] == "https://fal.example/1.png"


def test_an_image_budget_switched_off_writes_no_ledger(tool):
    _budget(tool._test_state)
    tool._test_state["config"]["media_budget"]["image"]["enabled"] = False
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is True
    assert not tool._test_state["ledger"].exists()


def test_images_returned_then_a_later_failure_keep_their_cost(tool, monkeypatch):
    _budget(tool._test_state)

    real_log = tool._debug.log_call
    failures = []

    def broken_once(*a, **k):
        if not failures:
            failures.append(1)
            raise OSError("disk full")
        return real_log(*a, **k)

    monkeypatch.setattr(tool._debug, "log_call", broken_once)
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is False
    [row] = _rows(tool._test_state)
    assert row["status"] == "failed"
    assert row["units"] == 1
    assert row["cost_eur"] == pytest.approx(0.045)


def test_the_upscaler_is_not_called_while_the_budget_is_on(tool, monkeypatch):
    _budget(tool._test_state)
    called = []
    monkeypatch.setattr(tool, "_upscale_image", lambda *a, **k: called.append(a) or None)
    out = json.loads(tool.image_generate_tool(prompt="x", upscale=True))
    assert out["success"] is True
    assert called == []


def test_an_interrupt_while_fal_works_keeps_the_cost(tool, monkeypatch):
    _budget(tool._test_state)

    def interrupted(handler, **_):
        raise tool.ImageGenerationInterrupted("interrupted")

    monkeypatch.setattr(tool, "_wait_fal_result", interrupted)
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is False
    [row] = _rows(tool._test_state)
    assert row["status"] == "failed"
    assert row["model"] == FLARE
    assert row["cost_eur"] == pytest.approx(0.045)


def test_the_row_profile_is_the_active_profile(tool, monkeypatch):
    monkeypatch.setattr("hermes_cli.profiles.get_active_profile_name", lambda: "carmen-backoffice")
    _budget(tool._test_state)
    tool.image_generate_tool(prompt="x")
    [row] = _rows(tool._test_state)
    assert row["profile"] == "carmen-backoffice"


def test_an_unreadable_budget_refuses_before_fal_is_called(tool, monkeypatch):
    _budget(tool._test_state)

    def broken_config():
        raise OSError("config.yaml unreadable")

    monkeypatch.setattr("hermes_cli.config.load_config", broken_config)
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is False
    assert out["error_type"] == "budget_unreadable"
    assert tool._test_state["calls"] == []
    assert not tool._test_state["ledger"].exists()


@pytest.mark.parametrize("fallback", [{}, {"media_budget": {"monthly_eur": 150, "image": {"enabled": True}}}])
def test_a_config_served_as_a_failed_read_refuses_the_image(tool, monkeypatch, fallback):
    """load_config serves defaults or a last good copy instead of raising: both refuse, fail closed."""
    from hermes_cli.config_read_errors import FailedConfigRead

    _budget(tool._test_state)
    monkeypatch.setattr("hermes_cli.config.load_config",
                        lambda: FailedConfigRead(fallback, error=PermissionError("config.yaml")))
    out = json.loads(tool.image_generate_tool(prompt="x"))
    assert out["success"] is False
    assert out["error_type"] == "budget_unreadable"
    assert tool._test_state["calls"] == []
    assert not tool._test_state["ledger"].exists()
