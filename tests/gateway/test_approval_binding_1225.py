"""An approval reaches only the request it was given for (BOARD #1225).

On 15.12.2026 a BOARD user typed "Confirm" while another turn of the same
chat was running. No approval was waiting in that session, so the gateway
interrupted the running turn and replayed "Confirm" into it as a "user
correction", with no idea what was being confirmed. A turn with a draft of its
own could have sent it.

The rules pinned here:

* a bare approval word ("Confirm", "Da", "Trimite", ...) with no approval
  waiting in its session never interrupts, steers or redirects the running
  turn; it waits as an ordinary next message;
* a real correction still interrupts the running turn, as before;
* a plain-text approval resolves a waiting request only when exactly one is
  waiting, and resolves it by its request id; with two waiting it resolves
  none;
* an approval button resolves the request it was sent for, not the oldest
  request of the session.
"""

import asyncio
import os
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Minimal Telegram stub so gateway.run and the Telegram adapter import
# without python-telegram-bot (same shape as test_telegram_approval_buttons).
if not ("telegram" in sys.modules and hasattr(sys.modules["telegram"], "__file__")):
    _tg = MagicMock()
    _tg.ext.ContextTypes.DEFAULT_TYPE = type(None)
    _tg.constants.ParseMode.MARKDOWN = "Markdown"
    _tg.constants.ParseMode.MARKDOWN_V2 = "MarkdownV2"
    _tg.constants.ParseMode.HTML = "HTML"
    _tg.constants.ChatType.PRIVATE = "private"
    _tg.constants.ChatType.GROUP = "group"
    _tg.constants.ChatType.SUPERGROUP = "supergroup"
    _tg.constants.ChatType.CHANNEL = "channel"
    _tg.error.NetworkError = type("NetworkError", (OSError,), {})
    _tg.error.TimedOut = type("TimedOut", (OSError,), {})
    _tg.error.BadRequest = type("BadRequest", (Exception,), {})
    for _name in ("telegram", "telegram.ext", "telegram.constants", "telegram.request"):
        sys.modules.setdefault(_name, _tg)
    sys.modules.setdefault("telegram.error", _tg.error)

from gateway.config import Platform, PlatformConfig  # noqa: E402
from gateway.platforms.base import (  # noqa: E402
    MessageEvent,
    MessageType,
    SessionSource,
    build_session_key,
)


def _source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="-1000000000001",
        chat_type="group",
        user_id="u-dragos",
        user_name="Dragos",
        thread_id="1",
    )


def _event(text: str) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=_source(),
        message_id="304122",
    )


def _clear_approvals() -> None:
    from tools import approval as mod

    with mod._lock:
        entries = [e for q in mod._gateway_queues.values() for e in q]
        mod._gateway_queues.clear()
        mod._gateway_notify_cbs.clear()
    for entry in entries:
        entry.event.set()


@pytest.fixture(autouse=True)
def _clean_approvals():
    _clear_approvals()
    yield
    _clear_approvals()


def _runner(mode: str = "interrupt"):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._busy_ack_ts = {}
    runner._draining = False
    runner._busy_input_mode = mode
    runner._busy_text_mode = "interrupt"
    runner._queued_events = {}
    runner.config = MagicMock()
    runner.config.group_sessions_per_user = True
    runner.config.thread_sessions_per_user = False
    runner.config.multiplex_profiles = False
    runner.session_store = None
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()
    runner._is_user_authorized = lambda _source: True
    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter._send_with_retry = AsyncMock(
        return_value=SimpleNamespace(success=True, message_id="reply1")
    )
    adapter._unwrap_ephemeral = lambda r: (r, 0) if isinstance(r, str) else (None, 0)
    adapter.config = MagicMock()
    adapter.config.extra = {}
    adapter._text_debounce = {}
    runner.adapters = {Platform.TELEGRAM: adapter}
    return runner, adapter


def _running_turn() -> MagicMock:
    """Turn B: the turn that is running when the human's message arrives."""
    agent = MagicMock()
    agent.get_activity_summary.return_value = {
        "api_call_count": 3,
        "max_iterations": 60,
        "current_tool": "mcp__magic__email_read",
        "last_activity_ts": time.time(),
        "last_activity_desc": "email_read",
        "seconds_since_activity": 1.0,
    }
    agent.steer.return_value = True
    agent.redirect.return_value = True
    return agent


def _sent_texts(adapter) -> list[str]:
    texts = []
    for call in adapter._send_with_retry.call_args_list:
        texts.append(str(call.kwargs.get("content", "")))
    return texts


# ---------------------------------------------------------------------------
# A bare approval word with nothing waiting never becomes a correction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["interrupt", "steer"])
@pytest.mark.parametrize("text", ["Confirm", "confirm.", "Da", "Trimite!", "ok"])
def test_bare_approval_word_does_not_enter_running_turn(mode, text):
    """#1225: "Confirm" typed while another turn runs, with no approval
    waiting in this session, must not interrupt/steer/redirect that turn.
    It waits as the next ordinary message, so it cannot approve anything."""
    runner, _adapter = _runner(mode)
    turn_b = _running_turn()
    sk = build_session_key(_source())
    runner._running_agents[sk] = turn_b
    runner._running_agents_ts[sk] = time.time() - 60

    handled = asyncio.run(runner._handle_active_session_busy_message(_event(text), sk))

    assert handled is True
    turn_b.interrupt.assert_not_called()
    turn_b.steer.assert_not_called()
    turn_b.redirect.assert_not_called()
    # Kept as an ordinary next message, not dropped.
    assert runner._queue_depth(sk, adapter=_adapter) == 1


def test_real_correction_still_interrupts_running_turn():
    """Today's behaviour for ordinary messages stays: a correction reaches
    the running turn."""
    runner, _adapter = _runner("interrupt")
    turn_b = _running_turn()
    sk = build_session_key(_source())
    runner._running_agents[sk] = turn_b
    runner._running_agents_ts[sk] = time.time() - 60

    text = "Nu, uită-te doar la emailurile de azi din Inbox"
    handled = asyncio.run(runner._handle_active_session_busy_message(_event(text), sk))

    assert handled is True
    turn_b.interrupt.assert_called_once_with(text)


# ---------------------------------------------------------------------------
# Plain-text approval resolves one request, by id, or none
# ---------------------------------------------------------------------------

def _pending(sk: str, label: str):
    from tools.approval import _ApprovalEntry, _gateway_queues, _lock

    entry = _ApprovalEntry({"command": label, "pattern_key": "mcp_elicitation"})
    with _lock:
        _gateway_queues.setdefault(sk, []).append(entry)
    return entry


def test_plaintext_confirm_with_one_waiting_request_resolves_it():
    runner, adapter = _runner("interrupt")
    turn_b = _running_turn()
    sk = build_session_key(_source())
    runner._running_agents[sk] = turn_b
    only = _pending(sk, "Trimit acest email? Către: a@example.test")

    handled = asyncio.run(runner._handle_active_session_busy_message(_event("Confirm"), sk))

    assert handled is True
    assert only.event.is_set() and only.result == "once"
    turn_b.interrupt.assert_not_called()


def test_plaintext_confirm_with_two_waiting_requests_resolves_none():
    """Two turns of one session each wait for a send approval. A bare
    "Confirm" cannot say which one it means, so it approves neither (the
    old code approved the oldest, i.e. possibly the other turn's email)."""
    runner, adapter = _runner("interrupt")
    turn_b = _running_turn()
    sk = build_session_key(_source())
    runner._running_agents[sk] = turn_b
    b_request = _pending(sk, "Trimit acest email? Către: b@example.test")
    a_request = _pending(sk, "Trimit acest email? Către: a@example.test")

    handled = asyncio.run(runner._handle_active_session_busy_message(_event("Confirm"), sk))

    assert handled is True
    assert not b_request.event.is_set()
    assert not a_request.event.is_set()
    turn_b.interrupt.assert_not_called()
    turn_b.steer.assert_not_called()
    # The human is told why nothing was approved.
    assert any("2" in t for t in _sent_texts(adapter))


def test_empty_approve_and_deny_are_ambiguous_with_two_waiting_requests():
    """Explicit empty commands follow the same no-FIFO rule as plain text."""
    from gateway.run import GatewayRunner

    runner, _adapter = _runner("interrupt")
    sk = build_session_key(_source())
    first = _pending(sk, "first")
    second = _pending(sk, "second")

    approve_event = _event("/approve")
    deny_event = _event("/deny")
    approve_event.get_command_args = lambda: ""
    deny_event.get_command_args = lambda: ""

    assert asyncio.run(runner._handle_approve_command(approve_event))
    assert asyncio.run(runner._handle_deny_command(deny_event))
    assert not first.event.is_set()
    assert not second.event.is_set()


def test_da_does_not_approve_a_shell_request():
    """Romanian send-consent words are scoped to elicitation approvals."""
    runner, _adapter = _runner("interrupt")
    sk = build_session_key(_source())
    pending = _pending(sk, "rm -rf /tmp/example")
    pending.data["pattern_key"] = "dangerous_command"

    asyncio.run(runner._handle_active_session_busy_message(_event("Da"), sk))

    assert not pending.event.is_set()


# ---------------------------------------------------------------------------
# The Telegram button resolves the request it was sent for
# ---------------------------------------------------------------------------

def _telegram_adapter():
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token"))
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    counter = iter(range(9000, 9100))
    adapter._bot.send_message = AsyncMock(
        side_effect=lambda **_kw: SimpleNamespace(message_id=next(counter))
    )
    return adapter


def _tap(adapter, callback_data: str):
    query = AsyncMock()
    query.data = callback_data
    query.message = MagicMock()
    query.message.chat_id = -1000000000001
    query.from_user = MagicMock()
    query.from_user.first_name = "Dragos"
    query.from_user.id = "u-dragos"
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    update = MagicMock()
    update.callback_query = query
    with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False):
        asyncio.run(adapter._handle_callback_query(update, MagicMock()))


def _buttons_sent(adapter, monkeypatch):
    """Capture the callback_data of every approval button the adapter sends."""
    sent: list[str] = []
    monkeypatch.setattr(
        "plugins.platforms.telegram.adapter.InlineKeyboardButton",
        lambda text, callback_data: sent.append(callback_data) or callback_data,
    )
    monkeypatch.setattr(
        "plugins.platforms.telegram.adapter.InlineKeyboardMarkup", lambda rows: rows
    )
    return sent


def test_button_resolves_the_request_it_was_sent_for(monkeypatch):
    """Two requests wait in one session; the human taps "Allow Once" under
    the NEWER one. Only that request may be approved — the old code
    resolved the oldest request of the session instead."""
    adapter = _telegram_adapter()
    sent = _buttons_sent(adapter, monkeypatch)
    sk = build_session_key(_source())
    older = _pending(sk, "Trimit acest email? Către: b@example.test")
    newer = _pending(sk, "Trimit acest email? Către: a@example.test")

    for entry in (older, newer):
        kwargs = dict(
            chat_id="-1000000000001",
            command=entry.data["command"],
            session_key=sk,
            description="Approval requested by MCP server 'magic'.",
        )
        if "request_id" in adapter.send_exec_approval.__code__.co_varnames:
            kwargs["request_id"] = entry.data["request_id"]
        asyncio.run(adapter.send_exec_approval(**kwargs))

    newer_once = [d for d in sent if d.startswith("ea:once:")][1]
    _tap(adapter, newer_once)

    assert newer.event.is_set() and newer.result == "once"
    assert not older.event.is_set()


# ---------------------------------------------------------------------------
# Two turns of one session, end to end through the real approval wait
# ---------------------------------------------------------------------------

def _start_send_turn(sk: str, recipient: str, outbox: list[str], prompts: list[dict]):
    """A turn whose email_send waits for the human's approval, through the
    real gateway approval wait. It sends only on an accepted approval."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from tools.approval import (
        register_gateway_notify,
        request_elicitation_consent,
        reset_current_session_key,
        set_current_session_key,
    )

    done = threading.Event()
    outcome: dict = {}

    def run():
        tokens = set_session_vars(platform="telegram", chat_id="-1000000000001")
        sk_token = set_current_session_key(sk)
        register_gateway_notify(sk, lambda data: prompts.append(dict(data)))
        try:
            answer = request_elicitation_consent(
                f"Trimit acest email?\n\nCătre: {recipient}",
                "Approval requested by MCP server 'magic'.",
                timeout_seconds=30,
                surface="mcp-elicitation/magic",
            )
            outcome["answer"] = answer
            if answer == "accept":
                outbox.append(recipient)
        finally:
            reset_current_session_key(sk_token)
            clear_session_vars(tokens)
            done.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return done, outcome


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_two_turns_one_session_confirm_sends_once_from_the_turn_that_asked(monkeypatch):
    """Brief test 1. Turn B (running) asked first for its own email; turn A
    asks for its email next. The human types "Confirm" (ambiguous: nothing
    may be sent), then taps "Allow Once" under A's prompt. A's email leaves
    exactly once; B's never leaves."""
    from tools.approval import list_gateway_approvals

    sk = build_session_key(_source())
    outbox: list[str] = []
    prompts: list[dict] = []

    b_done, b_outcome = _start_send_turn(sk, "b@example.test", outbox, prompts)
    assert _wait_for(lambda: len(list_gateway_approvals(sk)) == 1)
    a_done, a_outcome = _start_send_turn(sk, "a@example.test", outbox, prompts)
    assert _wait_for(lambda: len(list_gateway_approvals(sk)) == 2)

    # The human types "Confirm" while turn B runs.
    runner, _gw_adapter = _runner("interrupt")
    turn_b = _running_turn()
    runner._running_agents[sk] = turn_b
    asyncio.run(runner._handle_active_session_busy_message(_event("Confirm"), sk))
    time.sleep(0.2)
    assert outbox == []
    turn_b.interrupt.assert_not_called()

    # Then taps the button under A's prompt.
    tg = _telegram_adapter()
    sent = _buttons_sent(tg, monkeypatch)
    for data in prompts:
        kwargs = dict(
            chat_id="-1000000000001",
            command=data["command"],
            session_key=sk,
            description=data.get("description", ""),
        )
        if "request_id" in tg.send_exec_approval.__code__.co_varnames:
            kwargs["request_id"] = data.get("request_id")
        asyncio.run(tg.send_exec_approval(**kwargs))
    a_prompt_index = next(
        i for i, d in enumerate(prompts) if "a@example.test" in d["command"]
    )
    a_once = [d for d in sent if d.startswith("ea:once:")][a_prompt_index]
    _tap(tg, a_once)

    assert a_done.wait(5)
    assert outbox == ["a@example.test"]
    assert not b_done.is_set(), "B's approval must still be waiting, not approved"
    _clear_approvals()
    assert b_done.wait(5)
    assert outbox == ["a@example.test"]
    assert b_outcome["answer"] != "accept"


def test_gateway_passes_the_request_id_to_buttons_that_can_carry_it():
    """The approval prompt the gateway sends carries its request id to the
    Telegram buttons; adapters without the parameter are left as they were."""
    from gateway.run import _exec_approval_request_kwargs

    tg = _telegram_adapter()
    data = {"command": "x", "request_id": "r-123"}
    assert _exec_approval_request_kwargs(tg.send_exec_approval, data) == {
        "request_id": "r-123"
    }

    async def legacy_send_exec_approval(chat_id, command, session_key, description="", metadata=None):
        return None

    assert _exec_approval_request_kwargs(legacy_send_exec_approval, data) == {}
    assert _exec_approval_request_kwargs(tg.send_exec_approval, {"command": "x"}) == {}
