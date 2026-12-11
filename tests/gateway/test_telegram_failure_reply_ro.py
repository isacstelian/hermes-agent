"""A Telegram chat gets one Romanian sentence pair, not the provider's English text, when the turn failed on
credits, a broken provider response or a safety-filter refusal. Other platforms and other failures keep the
text the agent built; the raw provider text stays in the gateway log.

The agent results below come from the real builders (``_billing_failure_result``, ``site_copy`` and
``stamp_failure`` as agent/turn_response_check.py uses them, ``_content_policy_blocked_result``,
``exhausted_copy``), and the replies are read from what a fake adapter was asked to send."""

import asyncio
import logging
import re
import sys
import types
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import gateway.run as gateway_run
from agent.conversation_loop import _billing_failure_result, _content_policy_blocked_result
from agent.error_classifier import FailoverReason
from agent.turn_failure_copy import (
    content_policy_copy, exhausted_copy, invalid_response_failure_reason, site_copy, stamp_failure,
)
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.session import SessionEntry, SessionSource, build_session_key
from gateway.platforms.event import MessageEvent, MessageType

# The owner's text (isacstelian/magic-csuite#1179), spelled out here so a wording change shows in this file too.
RO = "Îmi pare rău, am o problemă tehnică și n-am putut să-ți răspund.\n\nTe rog să-mi scrii din nou mai târziu."

BILLING_RAW = "HTTP 402: You have no credits remaining on this key."
POLICY_RAW = "HTTP 400: this request was flagged for possible cybersecurity risk"
INVALID_HINT = "no choices in the response"


def _billing(unverified=False):
    classified = SimpleNamespace(reason=FailoverReason.billing, billing_unverified=unverified, retryable=False)
    return _billing_failure_result(
        classified=classified, summary=BILLING_RAW, messages=[], api_call_count=1,
        provider="openrouter", base_url="https://openrouter.ai/api/v1", model="m",
        guidance="Add credits at https://openrouter.ai/credits",
    )


def _invalid_response():
    # agent/turn_response_check.py: the give-up result of an empty or broken HTTP-200 body.
    attempts = 3
    return stamp_failure({
        "final_response": site_copy("invalid_response", label="OpenRouter", attempts=attempts, detail=INVALID_HINT),
        "messages": [], "completed": False, "api_calls": 1,
        "error": f"Invalid API response after {attempts} retries: {INVALID_HINT}",
        "failed": True,
    }, invalid_response_failure_reason(SimpleNamespace(error=None)), True)


def _invalid_response_embedded_429():
    # The same site, when the body embeds a provider error code: the reason follows the code.
    result = _invalid_response()
    stamp_failure(result, invalid_response_failure_reason(SimpleNamespace(error={"code": 429})), True)
    assert result["failure_reason"] == "rate_limit"
    return result


def _content_policy():
    return _content_policy_blocked_result(
        [], 1, final_response="⚠️ " + content_policy_copy(label="OpenAI", summary=POLICY_RAW),
        error_detail=POLICY_RAW,
    )


REPLACED = {
    "billing": (_billing, BILLING_RAW),
    "billing-unverified": (lambda: _billing(unverified=True), BILLING_RAW),
    "invalid-response": (_invalid_response, INVALID_HINT),
    "invalid-response-embedded-code": (_invalid_response_embedded_429, INVALID_HINT),
    "content-policy": (_content_policy, POLICY_RAW),
}


def _kept_rate_limit():
    result = {
        "final_response": exhausted_copy("rate_limit", label="OpenRouter", attempts=3, summary="HTTP 429: slow down"),
        "messages": [], "completed": False, "api_calls": 1, "failed": True, "error": "HTTP 429: slow down",
    }
    return stamp_failure(result, "rate_limit", True)


def _kept_timeout():
    result = {
        "final_response": exhausted_copy("timeout", label="OpenRouter", attempts=3, summary="read timed out"),
        "messages": [], "completed": False, "api_calls": 1, "failed": True, "error": "read timed out",
    }
    return stamp_failure(result, "timeout", True)


def _kept_usage_window():
    result = _billing()
    result["final_response"] = result["usage_window_message"] = "You've hit your daily limit · resets 15:56"
    return result


KEPT = {"rate-limit": _kept_rate_limit, "timeout": _kept_timeout, "usage-window": _kept_usage_window}


class CaptureAdapter(BasePlatformAdapter):
    def __init__(self, platform):
        super().__init__(PlatformConfig(enabled=True, token="fake-token"), platform)
        self.sent = []

    async def connect(self) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append(content)
        return SendResult(success=True, message_id="1")

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        return None

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}


def _make_runner(adapter, platform, result):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = GatewayConfig(platforms={platform: PlatformConfig(enabled=True, token="fake-token")})
    runner.adapters = {platform: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = SessionEntry(
        session_key=f"agent:main:{platform.value}:dm:42", session_id="sess-1",
        created_at=datetime.now(), updated_at=datetime.now(), platform=platform, chat_type="dm",
    )
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.has_platform_message_id = MagicMock(return_value=False)
    runner.session_store.transcript_tail_role = MagicMock(return_value="user")
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._session_db = None
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    full = {"tools": [], "history_offset": 0, "interrupted": False, "last_prompt_tokens": 0, **result}
    runner._run_agent = AsyncMock(return_value=full)
    return runner


async def _deliver(monkeypatch, tmp_path, platform, result):
    adapter = CaptureAdapter(platform)
    runner = _make_runner(adapter, platform, result)
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"})
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *_a, **_k: 100)
    monkeypatch.setenv(f"{platform.name}_HOME_CHANNEL", "42")  # else the first send is the "no home channel" hint
    adapter.set_message_handler(runner._handle_message)
    adapter._keep_typing = lambda *_a, **_k: asyncio.Event().wait()
    source = SessionSource(platform=platform, chat_id="42", chat_type="dm", user_id="42")
    event = MessageEvent(text="salut", source=source, message_id="m-1")
    await adapter._process_message_background(event, build_session_key(source))
    return adapter.sent


@pytest.mark.parametrize("case", list(REPLACED))
@pytest.mark.asyncio
async def test_telegram_gets_the_romanian_reply_and_the_raw_text_is_logged(case, monkeypatch, tmp_path, caplog):
    build, raw = REPLACED[case]
    result = build()
    assert raw in result["final_response"] + result["error"]  # the real builder emits the provider text
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _deliver(monkeypatch, tmp_path, Platform.TELEGRAM, result)
    assert sent == [RO]
    logged = [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]
    assert len(logged) == 1 and logged[0].levelno == logging.WARNING
    assert raw in logged[0].getMessage()


@pytest.mark.parametrize("case", list(REPLACED))
@pytest.mark.asyncio
async def test_other_platforms_keep_the_agent_text(case, monkeypatch, tmp_path, caplog):
    build, _raw = REPLACED[case]
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _deliver(monkeypatch, tmp_path, Platform.SLACK, build())
    assert len(sent) == 1 and RO not in sent[0] and "Te rog să-mi scrii" not in sent[0]
    assert not [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]


@pytest.mark.parametrize("case", list(KEPT))
@pytest.mark.asyncio
async def test_telegram_keeps_failures_that_are_not_the_three_cases(case, monkeypatch, tmp_path, caplog):
    result = KEPT[case]()
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _deliver(monkeypatch, tmp_path, Platform.TELEGRAM, result)
    assert len(sent) == 1 and "Te rog să-mi scrii" not in sent[0]
    assert not [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]


@pytest.mark.asyncio
async def test_telegram_keeps_a_successful_answer(monkeypatch, tmp_path):
    result = {"final_response": "Programarea ta e confirmată.", "messages": [], "completed": True, "api_calls": 1}
    assert await _deliver(monkeypatch, tmp_path, Platform.TELEGRAM, result) == ["Programarea ta e confirmată."]


@pytest.mark.parametrize("platform,expected", [(Platform.TELEGRAM, "ro"), (Platform.SLACK, "raw")])
@pytest.mark.asyncio
async def test_escaped_safety_filter_error_reply(platform, expected, caplog):
    """An exception that escapes the agent as a safety-filter refusal (gateway/run_turn_persistence.py)."""
    from gateway.run_turn_persistence import GatewayTurnPersistenceMixin
    from gateway.session_results import execution_result

    class _Runner(GatewayTurnPersistenceMixin):
        async_session_store = MagicMock()

        async def _hmwa_stop_typing_for_turn(self, _event, _source):
            return None

        async def _hmwa_retain_content_policy_refused_turn(self, *_a, **_k):
            return None

        def _session_state(self, _key):
            return SimpleNamespace(turn=SimpleNamespace(agent=SimpleNamespace(provider="openai")))

    error = Exception(POLICY_RAW)
    error.status_code = 400
    source = SimpleNamespace(platform=platform, chat_id="42", is_bot=False)
    prepared = SimpleNamespace(history=[], message_text=None)
    captured = {}
    token = execution_result.set(captured)
    try:
        with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
            reply = await _Runner()._hmwa_content_policy_error_reply(
                error, SimpleNamespace(source=source), source, None, "k", prepared)
    finally:
        execution_result.reset(token)
    if expected == "ro":
        assert reply == RO
        assert POLICY_RAW in captured["result"]["error"]
        assert any(POLICY_RAW in r.getMessage() for r in caplog.records)
    else:
        assert "Provider said" in reply and POLICY_RAW in reply
        assert not [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]
    assert captured["result"]["failure_reason"] == "content_policy_blocked"



# A queued chain (a message waiting when the failing turn ends: queue mode, /queue, a steer that falls back to
# the queue, an interrupt after the agent returned) sends the FIRST turn's reply from inside ``_run_agent``
# (``_run_agent_deliver_first_response``), not through the completion path the tests above drive.

async def _queued_chain(monkeypatch, tmp_path, platform, first_result):
    calls = []

    class _FirstThenOkAgent:
        def __init__(self, **_kwargs):
            self.tools = []

        def run_conversation(self, message, conversation_history=None, task_id=None, **_kwargs):
            calls.append(message)
            if len(calls) == 1:
                return first_result
            return {"final_response": "done-2", "messages": [], "api_calls": 1}

    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "dotenv", fake_dotenv)
    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = _FirstThenOkAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"})

    adapter = CaptureAdapter(platform)
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {platform: adapter}
    runner._voice_mode = {}
    runner._prefill_messages = []
    runner._ephemeral_system_prompt = ""
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._session_db = None
    runner._running_agents = {}
    runner.hooks = SimpleNamespace(loaded_hooks=False)
    runner.config = SimpleNamespace(thread_sessions_per_user=False, group_sessions_per_user=False, stt_enabled=False)
    runner._model = "openai/gpt-4.1-mini"
    runner._base_url = None

    source = SessionSource(platform=platform, chat_id="4242", chat_type="dm")
    session_key = f"agent:main:{platform.value}:dm:4242"
    adapter._pending_messages[session_key] = MessageEvent(
        text="alo?", message_type=MessageType.TEXT, source=source, message_id="queued-1")
    result = await runner._run_agent(
        message="salut", context_prompt="", history=[], source=source,
        session_id="sess-q", session_key=session_key)
    assert calls == ["salut", "alo?"]
    assert result["final_response"] == "done-2"
    return adapter.sent


@pytest.mark.parametrize("case", list(REPLACED))
@pytest.mark.asyncio
async def test_queued_chain_first_reply_on_telegram_is_the_romanian_reply(case, monkeypatch, tmp_path, caplog):
    build, raw = REPLACED[case]
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _queued_chain(monkeypatch, tmp_path, Platform.TELEGRAM, build())
    assert sent == [RO]
    logged = [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]
    assert len(logged) == 1 and logged[0].levelno == logging.WARNING
    assert raw in logged[0].getMessage()


@pytest.mark.parametrize("case", list(REPLACED))
@pytest.mark.asyncio
async def test_queued_chain_first_reply_on_other_platforms_keeps_the_agent_text(case, monkeypatch, tmp_path, caplog):
    build, _raw = REPLACED[case]
    result = build()
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _queued_chain(monkeypatch, tmp_path, Platform.SLACK, result)
    assert sent == [result["final_response"]]
    assert not [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]


@pytest.mark.parametrize("case", list(KEPT))
@pytest.mark.asyncio
async def test_queued_chain_first_reply_on_telegram_keeps_other_failures(case, monkeypatch, tmp_path, caplog):
    result = KEPT[case]()
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _queued_chain(monkeypatch, tmp_path, Platform.TELEGRAM, result)
    assert sent == [result["final_response"]]
    assert not [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]


@pytest.mark.asyncio
async def test_queued_chain_first_reply_on_telegram_keeps_a_successful_answer(monkeypatch, tmp_path):
    result = {"final_response": "Programarea ta e confirmată.", "messages": [], "completed": True, "api_calls": 1}
    assert await _queued_chain(monkeypatch, tmp_path, Platform.TELEGRAM, result) == ["Programarea ta e confirmată."]


# /background (gateway/run_background.py) runs its own agent and sends the result to the chat itself.

BG_PROMPT = "verifică stocul de vopsea"


async def _background(platform, result):
    from gateway.hooks import HookRegistry

    adapter = CaptureAdapter(platform)
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {platform: adapter}
    runner._voice_mode = {}
    runner._session_db = None
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._running_agents = {}
    runner._background_tasks = set()
    runner.session_store = MagicMock()
    runner.session_store.get_model_override.return_value = None
    runner.hooks = HookRegistry()
    agent = MagicMock()
    agent.run_conversation.return_value = result
    source = SessionSource(platform=platform, chat_id="4242", chat_type="dm", user_id="4242")
    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "fake"}), \
         patch("gateway.run._load_gateway_config", return_value={}), \
         patch("run_agent.AIAgent", return_value=agent):
        await runner._run_background_task(BG_PROMPT, source, "bg_test")
    return adapter.sent


def _bg_header():
    from agent.i18n import t
    return t("gateway.background.complete_header", preview=BG_PROMPT)


@pytest.mark.parametrize("case", list(REPLACED))
@pytest.mark.asyncio
async def test_background_result_on_telegram_is_the_romanian_reply(case, caplog):
    build, raw = REPLACED[case]
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _background(Platform.TELEGRAM, build())
    assert sent == [_bg_header() + RO]
    logged = [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]
    assert len(logged) == 1 and logged[0].levelno == logging.WARNING
    assert raw in logged[0].getMessage()


@pytest.mark.parametrize("case", list(REPLACED))
@pytest.mark.asyncio
async def test_background_result_on_other_platforms_keeps_the_agent_text(case, caplog):
    build, _raw = REPLACED[case]
    result = build()
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _background(Platform.SLACK, result)
    assert sent == [_bg_header() + result["final_response"]]
    assert not [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]


@pytest.mark.parametrize("case", list(KEPT))
@pytest.mark.asyncio
async def test_background_result_on_telegram_keeps_other_failures(case, caplog):
    result = KEPT[case]()
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _background(Platform.TELEGRAM, result)
    assert sent == [_bg_header() + result["final_response"]]
    assert not [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]


@pytest.mark.asyncio
async def test_background_result_on_telegram_keeps_a_successful_answer():
    result = {"final_response": "Stocul e în regulă.", "messages": [], "completed": True, "api_calls": 1}
    assert await _background(Platform.TELEGRAM, result) == [_bg_header() + "Stocul e în regulă."]

def test_the_invalid_response_prefix_is_the_one_the_loop_emits():
    """The embedded-code variant is recognised by the ``error`` prefix, so it must stay the loop's own."""
    source = (Path(__file__).resolve().parents[2] / "agent" / "turn_response_check.py").read_text(encoding="utf-8")
    from gateway.provider_failure_reply import _INVALID_RESPONSE_ERROR_PREFIXES
    assert re.search(r'"error": f"Invalid API response after \{max_retries\} retries: ', source)
    assert _INVALID_RESPONSE_ERROR_PREFIXES == ("Invalid API response after ",)


def test_the_constant_is_the_owners_text():
    from gateway.provider_failure_reply import TELEGRAM_PROVIDER_FAILURE_REPLY_RO
    assert TELEGRAM_PROVIDER_FAILURE_REPLY_RO == RO
