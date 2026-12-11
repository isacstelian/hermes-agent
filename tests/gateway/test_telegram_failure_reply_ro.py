"""A Telegram chat gets one Romanian sentence pair, not the provider's English text, when the turn failed on
credits, a broken provider response or a safety-filter refusal. Other platforms and other failures keep the
text the agent built; the raw provider text stays in the gateway log.

The agent results below come from the real builders in agent/conversation_loop.py
(``_billing_failure_result``, ``_content_policy_blocked_result`` with the loop's own copy, and the
invalid-response give-up, which the loop builds inline and a source check pins), and the replies are read
from what a fake adapter was asked to send."""

import asyncio
import logging
import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
from agent.conversation_loop import (
    _CONTENT_POLICY_RECOVERY_HINT, _billing_failure_result, _content_policy_blocked_result,
)
from agent.error_classifier import FailoverReason
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, MessageEvent, SendResult
from gateway.session import SessionEntry, SessionSource, build_session_key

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
    # agent/conversation_loop.py, "Max retries exceeded for invalid responses": the give-up result.
    final = f"Invalid API response after 3 retries: {INVALID_HINT}"
    return {"final_response": final, "messages": [], "completed": False, "api_calls": 1, "error": final,
            "failed": True}


def _content_policy():
    # The exception path: the provider's moderation error, as ``_content_policy_blocked_result`` carries it.
    return _content_policy_blocked_result(
        [], 1,
        final_response=("⚠️  The model provider's safety filter blocked this request (not a Hermes/gateway "
                        f"failure).\n\nProvider message: {POLICY_RAW}\n\n{_CONTENT_POLICY_RECOVERY_HINT}"),
        error_detail=POLICY_RAW,
    )


def _content_policy_refusal():
    # The HTTP-200 path: ``finish_reason=content_filter`` with the model's own explanation.
    return _content_policy_blocked_result(
        [], 1,
        final_response=("⚠️  The model declined to respond to this request (safety refusal — not a "
                        f"Hermes/gateway failure).\n\nModel's explanation: {POLICY_RAW}\n\n"
                        f"{_CONTENT_POLICY_RECOVERY_HINT}"),
        error_detail=POLICY_RAW,
    )


REPLACED = {
    "billing": (_billing, BILLING_RAW),
    "billing-unverified": (lambda: _billing(unverified=True), BILLING_RAW),
    "invalid-response": (_invalid_response, INVALID_HINT),
    "content-policy": (_content_policy, POLICY_RAW),
    "content-policy-refusal": (_content_policy_refusal, POLICY_RAW),
}


def _kept_rate_limit():
    # agent/conversation_loop.py, max retries exhausted on a non-billing reason.
    summary = "HTTP 429: slow down"
    return {"final_response": f"API call failed after 3 retries: {summary}", "messages": [], "api_calls": 1,
            "completed": False, "failed": True, "error": summary, "failure_reason": "rate_limit"}


def _kept_timeout():
    summary = "read timed out"
    return {"final_response": f"API call failed after 3 retries: {summary}", "messages": [], "api_calls": 1,
            "completed": False, "failed": True, "error": summary, "failure_reason": "timeout"}


def _kept_empty():
    return {"final_response": "(empty)", "messages": [], "api_calls": 1, "completed": False, "failed": True,
            "error": "Model returned no content"}


KEPT = {"rate-limit": _kept_rate_limit, "timeout": _kept_timeout, "empty-response": _kept_empty}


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
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()
    runner.session_store.has_platform_message_id = MagicMock(return_value=False)
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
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
    build, raw = REPLACED[case]
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _deliver(monkeypatch, tmp_path, Platform.SLACK, build())
    assert len(sent) == 1 and "Te rog să-mi scrii" not in sent[0]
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


def test_the_error_markers_are_the_ones_the_loop_emits():
    """Two cases are recognised by the ``error`` text the loop writes, so it must stay the loop's own."""
    source = (Path(__file__).resolve().parents[2] / "agent" / "conversation_loop.py").read_text(encoding="utf-8")
    from gateway.provider_failure_reply import _PROVIDER_FAILURE_ERROR_PREFIXES
    assert re.search(r'_final_response = f"Invalid API response after \{max_retries\} retries: ', source)
    assert re.search(r'"error": f"content_policy_blocked: \{error_detail\}"', source)
    assert _PROVIDER_FAILURE_ERROR_PREFIXES == ("content_policy_blocked: ", "Invalid API response after ")


def test_the_constant_is_the_owners_text():
    from gateway.provider_failure_reply import TELEGRAM_PROVIDER_FAILURE_REPLY_RO
    assert TELEGRAM_PROVIDER_FAILURE_REPLY_RO == RO


# The queued chain: a second message waits while the first turn fails, and ``_run_agent`` sends the first
# turn's reply itself (``_deliver_queued_first_response``) before it runs the waiting one. The agent class is
# stubbed at its import point; the runner, the drain and the send are the real ones.
QUEUED_CASES = tuple(REPLACED)
QUEUED_SESSION_KEY = "agent:main:telegram:dm:4242"


class _FailsThenAnswersAgent:
    first_result: dict = {}
    calls: list = []

    def __init__(self, **_kwargs):
        self.tools = []

    def run_conversation(self, message, conversation_history=None, task_id=None, **_kwargs):
        type(self).calls.append(message)
        if len(type(self).calls) == 1:
            return dict(type(self).first_result)
        return {"final_response": "done-2", "messages": [], "api_calls": 1}


def _queued_runner(adapter):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {adapter.platform: adapter}
    runner._voice_mode = {}
    runner._prefill_messages = []
    runner._ephemeral_system_prompt = ""
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._session_db = None
    runner._running_agents = {}
    runner.hooks = SimpleNamespace(loaded_hooks=False)
    runner.config = SimpleNamespace(thread_sessions_per_user=False, group_sessions_per_user=False,
                                    stt_enabled=False)
    runner._model = "openai/gpt-4.1-mini"
    runner._base_url = None
    return runner


class _StreamReportsFinalSent:
    """A stream consumer whose finalize succeeded with no payload on record: the gateway then trusts it."""
    final_response_sent = True

    def __init__(self, **_kwargs):
        pass

    def on_delta(self, _text):
        pass

    def finish(self):
        pass

    async def run(self):
        return None


async def _queued_chain(monkeypatch, tmp_path, platform, first_result, *, streaming=False):
    import sys
    import types

    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = _FailsThenAnswersAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"})
    _FailsThenAnswersAgent.calls = []
    _FailsThenAnswersAgent.first_result = first_result

    adapter = CaptureAdapter(platform)
    runner = _queued_runner(adapter)
    if streaming:
        from gateway.config import StreamingConfig
        runner.config.streaming = StreamingConfig(enabled=True)
        monkeypatch.setattr("gateway.stream_consumer.GatewayStreamConsumer", _StreamReportsFinalSent)
    source = SessionSource(platform=platform, chat_id="4242", chat_type="dm")
    adapter._pending_messages[QUEUED_SESSION_KEY] = MessageEvent(
        text="alo?", source=source, message_id="queued-1")
    result = await runner._run_agent(
        message="salut", context_prompt="", history=[], source=source,
        session_id="sess-q", session_key=QUEUED_SESSION_KEY)
    assert _FailsThenAnswersAgent.calls == ["salut", "alo?"]
    assert result["final_response"] == "done-2"
    return adapter.sent


@pytest.mark.parametrize("case", QUEUED_CASES)
@pytest.mark.asyncio
async def test_telegram_queued_chain_sends_the_romanian_reply_for_the_failed_turn(
        case, monkeypatch, tmp_path, caplog):
    build, raw = REPLACED[case]
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _queued_chain(monkeypatch, tmp_path, Platform.TELEGRAM, build())
    assert sent == [RO]
    logged = [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]
    assert len(logged) == 1 and raw in logged[0].getMessage()


@pytest.mark.asyncio
async def test_telegram_queued_chain_sends_the_romanian_reply_even_when_the_stream_reports_final_sent(
        monkeypatch, tmp_path):
    # The Romanian text is the gateway's own, so no stream can have carried it.
    sent = await _queued_chain(monkeypatch, tmp_path, Platform.TELEGRAM, _billing(), streaming=True)
    assert sent == [RO]


@pytest.mark.parametrize("case", QUEUED_CASES)
@pytest.mark.asyncio
async def test_slack_queued_chain_keeps_the_agent_text(case, monkeypatch, tmp_path, caplog):
    build, raw = REPLACED[case]
    result = build()
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _queued_chain(monkeypatch, tmp_path, Platform.SLACK, result)
    assert sent == [result["final_response"]] and raw in sent[0]
    assert not [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]


@pytest.mark.parametrize("case", list(KEPT))
@pytest.mark.asyncio
async def test_telegram_queued_chain_keeps_a_failure_that_is_not_the_three_cases(case, monkeypatch, tmp_path):
    result = KEPT[case]()
    sent = await _queued_chain(monkeypatch, tmp_path, Platform.TELEGRAM, result)
    assert len(sent) == 1 and "Te rog să-mi scrii" not in sent[0]
    if case != "empty-response":  # "(empty)" is rewritten by the existing empty-response normalization
        assert sent == [result["final_response"]]


@pytest.mark.asyncio
async def test_telegram_queued_chain_keeps_a_successful_answer(monkeypatch, tmp_path):
    result = {"final_response": "Programarea ta e confirmată.", "messages": [], "completed": True, "api_calls": 1}
    assert await _queued_chain(monkeypatch, tmp_path, Platform.TELEGRAM, result) == ["Programarea ta e confirmată."]


# /background: the task's result goes to the chat under the existing "Background task complete" header.
async def _background(monkeypatch, platform, result):
    from unittest.mock import patch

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
    source = SessionSource(platform=platform, user_id="42", chat_id="42", user_name="t")
    agent = MagicMock()
    agent.run_conversation.return_value = result
    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "fake"}), \
            patch("gateway.run._load_gateway_config", return_value={}), \
            patch("run_agent.AIAgent", return_value=agent):
        await runner._run_background_task("raport", source, "bg_1")
    return adapter.sent


BACKGROUND_HEADER = '✅ Background task complete\nPrompt: "raport"\n\n'


@pytest.mark.parametrize("case", QUEUED_CASES)
@pytest.mark.asyncio
async def test_telegram_background_task_sends_the_romanian_reply(case, monkeypatch, caplog):
    build, raw = REPLACED[case]
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _background(monkeypatch, Platform.TELEGRAM, build())
    assert sent == [BACKGROUND_HEADER + RO]
    logged = [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]
    assert len(logged) == 1 and raw in logged[0].getMessage()


@pytest.mark.asyncio
async def test_telegram_background_task_replaces_an_error_only_failure(monkeypatch):
    # No final_response: the task shows "Error: <error>", which for a safety-filter block is the raw text.
    result = {**_content_policy(), "final_response": ""}
    assert await _background(monkeypatch, Platform.TELEGRAM, result) == [BACKGROUND_HEADER + RO]


@pytest.mark.parametrize("case", QUEUED_CASES)
@pytest.mark.asyncio
async def test_background_task_keeps_the_agent_text_elsewhere(case, monkeypatch, caplog):
    build, raw = REPLACED[case]
    result = build()
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _background(monkeypatch, Platform.SLACK, result)
    assert sent == [BACKGROUND_HEADER + result["final_response"]] and raw in sent[0]
    assert not [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]


@pytest.mark.parametrize("case", list(KEPT))
@pytest.mark.asyncio
async def test_telegram_background_task_keeps_other_failures(case, monkeypatch, caplog):
    result = KEPT[case]()
    with caplog.at_level(logging.WARNING, logger="gateway.provider_failure_reply"):
        sent = await _background(monkeypatch, Platform.TELEGRAM, result)
    assert sent == [BACKGROUND_HEADER + result["final_response"]]
    assert not [r for r in caplog.records if r.name == "gateway.provider_failure_reply"]


@pytest.mark.asyncio
async def test_telegram_background_task_keeps_a_successful_answer(monkeypatch):
    ok = await _background(monkeypatch, Platform.TELEGRAM, {"final_response": "Gata.", "messages": []})
    assert ok == [BACKGROUND_HEADER + "Gata."]


# The shared entrepreneur gateway multiplexes profiles (``gateway.multiplex_profiles``): each secondary
# profile's Telegram adapter gets ``_make_profile_message_handler``, which stamps ``source.profile`` and hands
# the event to the same ``_handle_message``. The reply is decided on the platform and the agent result only, so
# a routed profile gets the same text as the root one.
@pytest.mark.parametrize("case", ("billing", "content-policy"))
@pytest.mark.asyncio
async def test_telegram_turn_of_a_multiplexed_profile_gets_the_romanian_reply(case, monkeypatch, tmp_path):
    build, _raw = REPLACED[case]
    adapter = CaptureAdapter(Platform.TELEGRAM)
    runner = _make_runner(adapter, Platform.TELEGRAM, build())
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"})
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *_a, **_k: 100)
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "42")
    seen_profiles = []
    real_handle = runner._handle_message

    async def _spy(event):
        seen_profiles.append(event.source.profile)
        return await real_handle(event)

    runner._handle_message = _spy
    adapter.set_message_handler(runner._make_profile_message_handler("salon-antreprenor"))
    adapter._keep_typing = lambda *_a, **_k: asyncio.Event().wait()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="42")
    event = MessageEvent(text="salut", source=source, message_id="m-1")
    await adapter._process_message_background(event, build_session_key(source))
    assert seen_profiles == ["salon-antreprenor"]
    assert adapter.sent == [RO]
