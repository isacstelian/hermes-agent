"""An MCP send approval belongs to its call (BOARD #558, #563, #1225).

``email_send`` (and ``drive share``) on the magic MCP server ask the human
through an MCP elicitation and act only on ``accept``. Before this fix:

* the approval wait (300 s) was not shorter than the tool call timeout
  (300 s), so an unanswered approval surfaced as an opaque
  ``MCP call failed: TimeoutError`` and the agent could not tell whether
  anything was sent (#558, #563);
* when the call ended first (timeout or a user interrupt), its approval
  stayed open. A late tap or a later "Confirm" still approved it and the
  server, which never learned that the client gave up, sent the email —
  while the agent had been told the call failed and might send it again.

These tests drive the real tool handler, the real MCP event loop, the real
elicitation handler and the real gateway approval wait. Only the MCP server
is fake: like magic's, it asks for consent and sends only on ``accept``, and
its handler keeps running when the client stops waiting.
"""

import asyncio
import contextvars
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("mcp.types")

from tools import mcp_tool  # noqa: E402


SESSION = "agent:main:telegram:group:-1000000000001:62"


def _text(text: str):
    return SimpleNamespace(
        content=[SimpleNamespace(text=text)],
        isError=False,
        structuredContent=None,
    )


class _FakeMagicSession:
    """magic's email_send: consent through elicitation, send only on accept."""

    def __init__(self, server, outbox, *, delay_before_consent=0.0):
        self._server = server
        self._outbox = outbox
        self._delay = delay_before_consent
        self.handlers: list[asyncio.Task] = []

    async def call_tool(self, name, arguments=None, **_kwargs):
        loop = asyncio.get_running_loop()
        # The server-side handler runs in its own task with an empty context,
        # like the SDK's receive loop, and survives the client giving up.
        task = loop.create_task(
            self._serve(dict(arguments or {})), context=contextvars.Context()
        )
        self.handlers.append(task)
        return await asyncio.shield(task)

    async def _serve(self, args):
        if self._delay:
            await asyncio.sleep(self._delay)
        params = SimpleNamespace(
            mode="form",
            message=f"Trimit acest email?\n\nCătre: {args['to']}",
            requested_schema={},
        )
        answer = await self._server._elicitation(None, params)
        if getattr(answer, "action", None) == "accept":
            self._outbox.append(args["to"])
            return _text("Email trimis.")
        return _text(
            "consent_declined: Utilizatorul nu a aprobat trimiterea. "
            "Emailul NU a fost trimis."
        )


def _clear_approvals() -> None:
    from tools import approval as mod

    with mod._lock:
        entries = [e for q in mod._gateway_queues.values() for e in q]
        mod._gateway_queues.clear()
        mod._gateway_notify_cbs.clear()
    for entry in entries:
        entry.event.set()


@pytest.fixture
def magic(monkeypatch):
    """A connected fake 'magic' server on the real MCP loop."""
    _clear_approvals()
    loop_was_running = mcp_tool._mcp_loop is not None and mcp_tool._mcp_loop.is_running()
    mcp_tool._ensure_mcp_loop()
    outbox: list[str] = []
    server = SimpleNamespace(
        name="magic",
        session=None,
        _config={},
        _rpc_lock=asyncio.Lock(),
        _pending_call_context=None,
        _pending_call_approvals=None,
    )
    server._elicitation = mcp_tool.ElicitationHandler("magic", {}, owner=server)
    server.session = _FakeMagicSession(server, outbox)
    monkeypatch.setitem(mcp_tool._servers, "magic", server)
    monkeypatch.setattr(mcp_tool, "_server_error_counts", {})
    yield SimpleNamespace(server=server, outbox=outbox)
    _clear_approvals()
    # Let the fake server's handlers finish so no task outlives the test.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not all(
        t.done() for t in server.session.handlers
    ):
        time.sleep(0.02)
    if not loop_was_running:
        mcp_tool._stop_mcp_loop()


def _start_turn(
    tool_timeout: float,
    to: str = "client@example.test",
    tool_name: str = "email_send",
):
    """Run email_send from a gateway turn thread; the human sees prompts."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from tools.approval import (
        register_gateway_notify,
        reset_current_session_key,
        set_current_session_key,
    )

    prompts: list[dict] = []
    box: dict = {}

    def run():
        tokens = set_session_vars(platform="telegram", chat_id="-1000000000001")
        sk_token = set_current_session_key(SESSION)
        register_gateway_notify(SESSION, lambda data: prompts.append(dict(data)))
        started = time.monotonic()
        try:
            handler = mcp_tool._make_tool_handler("magic", tool_name, tool_timeout)
            box["result"] = handler({"to": to})
        finally:
            box["elapsed"] = time.monotonic() - started
            reset_current_session_key(sk_token)
            clear_session_vars(tokens)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, prompts, box


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _approval(result: str) -> dict:
    parsed = json.loads(result)
    assert isinstance(parsed, dict), result
    assert "approval" in parsed, f"no structured approval outcome in {result!r}"
    return parsed["approval"]


def test_unanswered_approval_expires_before_the_call_with_a_readable_result(magic):
    """#558: nobody answers. The approval must expire before the call
    timeout and the agent must read 'expired, nothing sent' instead of an
    opaque MCP TimeoutError."""
    thread, prompts, box = _start_turn(tool_timeout=2.0)
    thread.join(10)

    assert not thread.is_alive()
    assert len(prompts) == 1
    assert "TimeoutError" not in box["result"], box["result"]
    approval = _approval(box["result"])
    assert approval["status"] == "expired"
    assert approval["action_executed"] is False
    assert approval["request_id"] == prompts[0]["request_id"]
    assert box["elapsed"] < 2.0
    assert magic.outbox == []
    from tools.approval import list_gateway_approvals

    assert list_gateway_approvals(SESSION) == []


def test_declined_approval_returns_a_readable_refusal(magic):
    """The human taps Deny: same structured shape, status 'declined'."""
    from tools.approval import resolve_gateway_approval

    thread, prompts, box = _start_turn(tool_timeout=30.0)
    assert _wait_for(lambda: len(prompts) == 1)
    assert resolve_gateway_approval(
        SESSION, "deny", request_id=prompts[0]["request_id"]
    ) == 1
    thread.join(10)

    approval = _approval(box["result"])
    assert approval["status"] == "declined"
    assert approval["action_executed"] is False
    assert magic.outbox == []


def test_accepted_approval_sends_once_and_keeps_the_plain_result(magic):
    """The happy path is unchanged: one tap, one email, the server's text."""
    from tools.approval import resolve_gateway_approval

    thread, prompts, box = _start_turn(tool_timeout=30.0)
    assert _wait_for(lambda: len(prompts) == 1)
    assert resolve_gateway_approval(
        SESSION, "once", request_id=prompts[0]["request_id"]
    ) == 1
    thread.join(10)

    assert json.loads(box["result"]) == {"result": "Email trimis."}
    assert magic.outbox == ["client@example.test"]


def test_drive_share_uses_the_same_bound_consent_guard(magic):
    """Drive sharing also requires the call's own elicitation approval."""
    from tools.approval import resolve_gateway_approval

    thread, prompts, box = _start_turn(
        tool_timeout=30.0, to="drive-file-123", tool_name="drive_share",
    )
    assert _wait_for(lambda: len(prompts) == 1)
    assert resolve_gateway_approval(
        SESSION, "deny", request_id=prompts[0]["request_id"],
    ) == 1
    thread.join(10)

    approval = _approval(box["result"])
    assert approval["status"] == "declined"
    assert approval["action_executed"] is False
    assert magic.outbox == []


def test_interrupted_call_withdraws_its_approval_so_a_late_confirm_sends_nothing(magic):
    """#1225 double-send path: the user writes something new while the
    approval is open, so the turn is interrupted and the agent is told the
    call did not finish. A later "Confirm" (or a late tap) must not approve
    the abandoned request and make the server send anyway."""
    from tools.approval import resolve_gateway_approval
    from tools.interrupt import set_interrupt

    thread, prompts, box = _start_turn(tool_timeout=30.0)
    assert _wait_for(lambda: len(prompts) == 1)
    set_interrupt(True, thread_id=thread.ident)
    try:
        thread.join(10)
    finally:
        set_interrupt(False, thread_id=thread.ident)
    assert "interrupted" in box["result"]

    # The human now types "Confirm" (FIFO resolve, as the plain-text path
    # and the old Telegram button did) and also taps the old prompt.
    late_confirm = resolve_gateway_approval(SESSION, "once")
    late_tap = resolve_gateway_approval(
        SESSION, "once", request_id=prompts[0]["request_id"]
    )
    assert _wait_for(lambda: all(t.done() for t in magic.server.session.handlers))

    assert (late_confirm, late_tap) == (0, 0)
    assert magic.outbox == []
    approval = _approval(box["result"])
    assert approval["status"] == "withdrawn"
    assert approval["action_executed"] is False


def test_elicitation_without_a_call_in_flight_is_declined_unprompted():
    """Guard: a consent request that belongs to no call of ours (the call
    already ended) is answered 'no' without showing the human a prompt."""
    owner = SimpleNamespace(_pending_call_context=None, _pending_call_approvals=None)
    handler = mcp_tool.ElicitationHandler("magic", {}, owner=owner)
    params = SimpleNamespace(mode="form", message="Trimit acest email?", requested_schema={})

    with patch("tools.approval.request_elicitation_consent", return_value="accept") as consent:
        result = asyncio.run(handler(context=None, params=params))

    assert result.action == "decline"
    consent.assert_not_called()
