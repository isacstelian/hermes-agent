"""What a tool guard needs to know about the message that started a turn.

A plugin that refuses an action unless the user typed the request in one plain
message must see: forwarded input (also when the adapter merged it into a typed
message, or the typed message replies to it), gateway commands such as
``/retry``, messages that arrived while the agent was busy, anything that
reached the chat during the turn, and turns started by the system.
"""

import asyncio
import contextvars
import importlib
import inspect
import sys
import time
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway import inbound_ledger
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import MessageEvent, MessageType, SessionSource


@pytest.fixture(autouse=True)
def _clean_ledger():
    inbound_ledger.clear()
    yield
    inbound_ledger.clear()


def _event(message_id="100", *, forwarded=False, chat_id="555", chat_type="dm",
           internal=False, text="x", media=None, metadata=None):
    meta = dict(metadata or {})
    if forwarded:
        meta["forwarded"] = True
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type=chat_type),
        message_id=message_id,
        metadata=meta,
        internal=internal,
        media_urls=list(media or []),
        media_types=["image/jpeg"] * len(media or []),
        allow_gateway_control=not forwarded,
    )


def _entry(message_id="100", chat_id="555"):
    return inbound_ledger.lookup("telegram", chat_id, message_id)


def _make_adapter():
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = object.__new__(TelegramAdapter)
    adapter._platform = Platform.TELEGRAM
    adapter.platform = Platform.TELEGRAM
    adapter.config = PlatformConfig(enabled=True, token="test-token")
    adapter._running = True
    adapter._drop_delayed_deliveries = False
    adapter._pending_text_batches = {}
    adapter._pending_text_batch_tasks = {}
    adapter._pending_photo_batches = {}
    adapter._pending_photo_batch_tasks = {}
    adapter._media_group_events = {}
    adapter._media_group_tasks = {}
    adapter._text_batch_delay_seconds = 0.05
    adapter._media_batch_delay_seconds = 0.05
    adapter._active_sessions = {}
    adapter._pending_messages = {}
    adapter._held_inbound_events = []
    adapter._held_inbound_redispatch_task = None
    adapter.HELD_INBOUND_MAX = 64
    adapter._message_handler = AsyncMock()
    adapter.handle_message = AsyncMock()
    return adapter


class TestLedger:
    def test_records_a_plain_message(self):
        inbound_ledger.record(_event("100"), busy=False)
        entry = _entry()
        assert entry.chat_type == "dm"
        assert (entry.forwarded, entry.merged, entry.command, entry.busy) == (
            False, False, False, False,
        )

    def test_records_every_flag(self):
        inbound_ledger.record(
            _event("100", text="/retry",
                   metadata={"forwarded": True, "merged": True, "reply_to_forwarded": True}),
            busy=True,
        )
        entry = _entry()
        assert entry.forwarded and entry.merged and entry.reply_to_forwarded
        assert entry.command and entry.busy

    def test_internal_events_are_not_recorded(self):
        inbound_ledger.record(_event("100", internal=True), busy=False)
        assert _entry() is None
        assert inbound_ledger.lookup("telegram", "555", "") is None

    def test_arrived_after_and_previous_follow_arrival_not_ids(self):
        inbound_ledger.record(_event("500"), busy=False)
        turn = _entry("500")
        assert inbound_ledger.arrived_after(turn) is False
        # A forwarded photo with a smaller id that reached us later.
        inbound_ledger.record(_event("499", forwarded=True), busy=True)
        assert inbound_ledger.arrived_after(turn) is True
        inbound_ledger.record(_event("501"), busy=False)
        assert inbound_ledger.previous(_entry("501")).message_id == "499"
        assert inbound_ledger.previous(turn) is None
        # Other chats never count.
        inbound_ledger.record(_event("900", chat_id="556"), busy=False)
        assert inbound_ledger.previous(_entry("900", "556")) is None

    def test_events_without_an_id_still_count_as_arrivals(self):
        inbound_ledger.record(_event("500"), busy=False)
        inbound_ledger.record(_event(None), busy=True)
        assert inbound_ledger.arrived_after(_entry("500")) is True

    def test_an_edit_cannot_launder_a_flag(self):
        inbound_ledger.record(_event("100", text="/x", metadata={"forwarded": True}), busy=True)
        inbound_ledger.record(_event("100"), busy=False)
        entry = _entry()
        assert entry.forwarded and entry.command and entry.busy

    def test_old_entries_expire(self):
        inbound_ledger.record(_event("100"), busy=False, now=1000.0, monotonic_now=10.0)
        inbound_ledger.record(
            _event("200"), busy=False,
            now=1000.0 + inbound_ledger.MAX_AGE_SECONDS + 1,
            monotonic_now=10.0 + inbound_ledger.MAX_AGE_SECONDS + 1,
        )
        assert _entry("100") is None

    def test_a_failed_record_degrades_the_ledger(self):
        class Broken:
            internal = False

            @property
            def source(self):
                raise RuntimeError("boom")

        hour = inbound_ledger.DEGRADED_SECONDS
        assert inbound_ledger.degraded() is False
        inbound_ledger.record(Broken(), busy=False, now=5000.0, monotonic_now=70.0)
        assert inbound_ledger.degraded(now=5000.0 + hour, monotonic_now=70.0 + hour) is True
        assert inbound_ledger.degraded(now=5001.0 + hour, monotonic_now=71.0 + hour) is False
        # A wall clock that jumps a day ahead does not end it early.
        assert inbound_ledger.degraded(now=5000.0 + 86400, monotonic_now=80.0) is True

    def test_entries_carry_a_monotonic_stamp(self):
        inbound_ledger.record(_event("100"), busy=False, now=1000.0, monotonic_now=42.0)
        entry = _entry()
        assert (entry.seen_at, entry.seen_monotonic) == (1000.0, 42.0)
        before = time.monotonic()
        inbound_ledger.record(_event("101"), busy=False)
        after = time.monotonic()
        assert before <= _entry("101").seen_monotonic <= after

    def test_a_wall_clock_jump_of_a_day_does_not_evict_a_recent_forward(self):
        inbound_ledger.record(_event("100", forwarded=True), busy=False,
                              now=1000.0, monotonic_now=10.0)
        inbound_ledger.record(_event("101"), busy=False,
                              now=1000.0 + 90_000, monotonic_now=30.0)
        assert _entry("100") is not None
        assert inbound_ledger.previous(_entry("101")).forwarded is True

    def test_a_failed_record_stamps_both_clocks(self):
        class Broken:
            internal = False

            @property
            def source(self):
                raise RuntimeError("boom")

        wall, mono = time.time(), time.monotonic()
        inbound_ledger.record(Broken(), busy=False)
        assert wall <= inbound_ledger._degraded_at <= time.time()
        assert mono <= inbound_ledger._degraded_monotonic <= time.monotonic()

    def test_degraded_holds_while_either_clock_says_so(self):
        class Broken:
            internal = False

            @property
            def source(self):
                raise RuntimeError("boom")

        hour = inbound_ledger.DEGRADED_SECONDS
        inbound_ledger.record(Broken(), busy=False, now=5000.0, monotonic_now=70.0)
        # Monotonic says the hour passed, the wall clock says 10 s: still degraded.
        assert inbound_ledger.degraded(now=5010.0, monotonic_now=71.0 + hour) is True


class TestTelegramForwardDetection:
    @pytest.mark.parametrize(
        "field,value",
        [
            ("forward_origin", object()),
            ("forward_date", 1),
            ("forward_from", object()),
            ("forward_from_chat", object()),
            ("forward_sender_name", "Ana"),
            ("is_automatic_forward", True),
        ],
    )
    def test_every_forward_form(self, field, value):
        from plugins.platforms.telegram.adapter import _telegram_message_is_forwarded

        assert _telegram_message_is_forwarded(SimpleNamespace(**{field: value})) is True

    def test_typed_message(self):
        from plugins.platforms.telegram.adapter import _telegram_message_is_forwarded

        assert _telegram_message_is_forwarded(SimpleNamespace(text="hi")) is False

    def test_replies_to_forwarded_or_foreign_messages(self):
        from plugins.platforms.telegram.adapter import _telegram_reply_is_forwarded

        forwarded = SimpleNamespace(forward_origin=object())
        assert _telegram_reply_is_forwarded(SimpleNamespace(reply_to_message=forwarded)) is True
        assert _telegram_reply_is_forwarded(SimpleNamespace(external_reply=object())) is True
        typed = SimpleNamespace(text="hi")
        assert _telegram_reply_is_forwarded(SimpleNamespace(reply_to_message=typed)) is False
        assert _telegram_reply_is_forwarded(SimpleNamespace()) is False


class TestBuiltEvents:
    @staticmethod
    def _message(**extra):
        values = dict(
            chat=SimpleNamespace(id=111, type="private", title=None, full_name="Ana"),
            from_user=SimpleNamespace(id=42, full_name="Ana"),
            text="/approve",
            message_thread_id=None,
            message_id=1001,
            reply_to_message=None,
            quote=None,
            date=None,
            forum_topic_created=None,
        )
        values.update(extra)
        return SimpleNamespace(**values)

    @staticmethod
    def _build(message):
        from plugins.platforms.telegram.adapter import TelegramAdapter

        adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***", extra={}))
        return adapter._build_message_event(message, MessageType.TEXT)

    def test_forwarded_text_is_flagged_and_never_a_command(self):
        event = self._build(self._message(forward_origin=object()))
        assert event.metadata.get("forwarded") is True
        assert event.allow_gateway_control is False
        assert event.get_command() is None

    def test_typed_text_keeps_gateway_control(self):
        event = self._build(self._message())
        assert not event.metadata.get("forwarded")
        assert not event.metadata.get("reply_to_forwarded")
        assert event.allow_gateway_control is True
        assert event.get_command() == "approve"

    def test_a_reply_to_a_forwarded_message_is_flagged(self):
        reply = SimpleNamespace(
            message_id=900, text="inchide-o pe Maria", caption=None,
            forward_origin=object(),
        )
        event = self._build(self._message(text="da", reply_to_message=reply))
        assert event.metadata.get("reply_to_forwarded") is True
        assert not event.metadata.get("forwarded")


class TestMergesAreMarked:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "first,second,forwarded",
        [(False, True, True), (True, False, True), (False, False, False)],
    )
    async def test_text_batch(self, first, second, forwarded):
        adapter = _make_adapter()
        adapter._enqueue_text_event(_event("100", forwarded=first, text="uite"))
        adapter._enqueue_text_event(_event("101", forwarded=second, text="inchide-o pe Maria"))
        await asyncio.sleep(0.3)
        adapter.handle_message.assert_called_once()
        merged = adapter.handle_message.call_args[0][0]
        assert merged.metadata.get("merged") is True
        assert bool(merged.metadata.get("forwarded")) is forwarded
        assert merged.allow_gateway_control is (not forwarded)

    @pytest.mark.asyncio
    async def test_a_single_text_is_not_merged(self):
        adapter = _make_adapter()
        adapter._enqueue_text_event(_event("100", text="inchide-o pe Maria"))
        await asyncio.sleep(0.3)
        event = adapter.handle_message.call_args[0][0]
        assert not event.metadata.get("merged")

    @pytest.mark.asyncio
    async def test_photo_batch(self):
        adapter = _make_adapter()
        adapter._enqueue_photo_event("k", _event("100", media=["/a.jpg"]))
        adapter._enqueue_photo_event("k", _event("101", forwarded=True, media=["/b.jpg"]))
        pending = adapter._pending_photo_batches["k"]
        assert pending.metadata.get("merged") and pending.metadata.get("forwarded")
        for task in list(adapter._pending_photo_batch_tasks.values()):
            task.cancel()

    @pytest.mark.asyncio
    async def test_media_group(self):
        adapter = _make_adapter()
        await adapter._queue_media_group_event("g", _event("100", media=["/a.jpg"]))
        await adapter._queue_media_group_event("g", _event("101", forwarded=True, media=["/b.jpg"]))
        pending = adapter._media_group_events["g"]
        assert pending.metadata.get("merged") and pending.metadata.get("forwarded")
        for task in list(adapter._media_group_tasks.values()):
            task.cancel()


class _Stop(Exception):
    pass


class TestBaseAdapterRecordsBeforeBusyBranch:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("busy", [False, True])
    async def test_records_with_the_busy_state(self, monkeypatch, busy):
        from gateway.platforms import base
        from gateway.session import build_session_key

        seen = []

        def fake_record(event, *, busy):
            seen.append((event, busy))
            raise _Stop

        monkeypatch.setattr(base, "_record_inbound", fake_record)
        event = _event("101")
        key = build_session_key(event.source, group_sessions_per_user=True,
                                thread_sessions_per_user=False, profile=None)
        adapter = SimpleNamespace(
            _message_handler=AsyncMock(),
            config=SimpleNamespace(extra={}),
            _active_sessions={key: asyncio.Event()} if busy else {},
            _heal_stale_session_lock=lambda _key: None,
        )
        with pytest.raises(_Stop):
            await base.BasePlatformAdapter.handle_message(adapter, event)
        assert seen == [(event, busy)]

    def test_the_real_record_never_raises(self, monkeypatch):
        from gateway.platforms import base

        monkeypatch.setattr(
            inbound_ledger, "_platform_value", lambda _s: (_ for _ in ()).throw(RuntimeError())
        )
        base._record_inbound(_event("100"), busy=False)
        assert inbound_ledger.degraded() is True


class TestTurnMarker:
    def test_session_context_marker(self):
        from gateway import session_context as sc

        def run():
            assert sc.current_turn_is_internal() is None
            sc.set_current_message_context("100", None, None)
            assert sc.current_turn_is_internal() is False
            sc.set_current_message_context("100", None, None, internal=True)
            assert sc.current_turn_is_internal() is True

        contextvars.Context().run(run)

    def test_which_events_start_a_user_turn(self):
        from gateway.run import _turn_is_internal

        assert _turn_is_internal(_event("100")) is False
        assert _turn_is_internal(_event("100", internal=True)) is True
        # Goal continuations and heartbeats carry no id of their own.
        assert _turn_is_internal(_event(None)) is True
        assert _turn_is_internal(_event("")) is True

    def test_the_main_turn_binds_the_marker_from_its_event(self):
        import gateway.run as gateway_run

        source = inspect.getsource(gateway_run.GatewayRunner._handle_message_with_agent)
        assert "internal=_turn_is_internal(event)" in source

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "pending,expected",
        [
            ({"message_id": "queued-2"}, False),
            ({"message_id": "queued-2", "internal": True}, True),
            ({"message_id": None}, True),
        ],
    )
    async def test_a_queued_follow_up_binds_the_marker(self, monkeypatch, tmp_path,
                                                        pending, expected):
        from gateway.session import SessionSource as Source
        from gateway.session_context import (
            clear_session_vars,
            current_turn_is_internal,
            set_current_message_context,
            set_session_vars,
        )
        from tests.gateway.test_queued_native_image_session_key import (
            CaptureAdapter,
            CaptureQueuedNativeImageAgent,
            _make_runner,
        )

        markers = []

        class Agent(CaptureQueuedNativeImageAgent):
            calls = []

            def run_conversation(self, message, conversation_history=None, task_id=None):
                markers.append(current_turn_is_internal())
                return super().run_conversation(message, conversation_history, task_id)

        fake_dotenv = types.ModuleType("dotenv")
        fake_dotenv.load_dotenv = lambda *args, **kwargs: None
        monkeypatch.setitem(sys.modules, "dotenv", fake_dotenv)
        fake_run_agent = types.ModuleType("run_agent")
        fake_run_agent.AIAgent = Agent
        monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)
        gateway_run = importlib.import_module("gateway.run")
        monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})

        adapter = CaptureAdapter()
        runner = _make_runner(adapter)
        source = Source(platform=Platform.TELEGRAM, chat_id="chat-1", chat_type="dm")
        session_key = "agent:main:telegram:dm:chat-1"
        adapter._pending_messages[session_key] = MessageEvent(
            text="queued", message_type=MessageType.TEXT, source=source,
            message_id=pending.get("message_id"), internal=pending.get("internal", False),
        )
        tokens = set_session_vars(platform="telegram", message_id="first-1")
        set_current_message_context("first-1", None, None)
        try:
            await runner._run_agent(
                message="first turn", context_prompt="", history=[], source=source,
                session_id="sess-marker", session_key=session_key,
            )
        finally:
            clear_session_vars(tokens)
        assert markers == [False, expected]


class TestForwardedRepliesStillAnswerClarify:
    @staticmethod
    def _forwarded(session_source):
        return MessageEvent(
            text="Factura 123, 450 lei",
            message_type=MessageType.TEXT,
            source=session_source,
            message_id="msg9",
            metadata={"forwarded": True},
            allow_gateway_control=False,
        )

    def test_helper(self):
        from gateway.platforms.base import _may_answer_clarify

        assert _may_answer_clarify(_event("1")) is True
        assert _may_answer_clarify(_event("1", forwarded=True)) is True
        internal = _event("1")
        internal.allow_gateway_control = False
        assert _may_answer_clarify(internal) is False

    @pytest.mark.asyncio
    async def test_the_runner_intercept_takes_a_forwarded_answer(self):
        from tests.gateway import test_clarify_thread_followup_not_swallowed as h
        from tools import clarify_gateway as cm

        h._clear_clarify_state()
        runner = h._make_runner(h._StubAdapter())
        cm.register("cl-open", h.SESSION_KEY, "Care e factura?", None)
        event = self._forwarded(h._event("x").source)
        await h._dispatch(runner, event)
        with cm._lock:
            entry = cm._entries.get("cl-open")
        assert entry is not None and entry.event.is_set()
        assert entry.response == "Factura 123, 450 lei"
        h._clear_clarify_state()

    @pytest.mark.asyncio
    async def test_a_busy_session_routes_a_forwarded_answer_to_clarify(self, monkeypatch):
        from tests.gateway import test_clarify_thread_followup_not_swallowed as h
        from tools import clarify_gateway as cm

        h._clear_clarify_state()
        adapter = h._StubAdapter()
        adapter._message_handler = AsyncMock(return_value=None)
        event = self._forwarded(h._event("x").source)
        from gateway.session import build_session_key

        key = build_session_key(event.source, group_sessions_per_user=True,
                                thread_sessions_per_user=False, profile=None)
        adapter._active_sessions[key] = asyncio.Event()
        monkeypatch.setattr(adapter, "_heal_stale_session_lock", lambda _key: None)
        cm.register("cl-open", key, "Care e factura?", None)
        await adapter.handle_message(event)
        adapter._message_handler.assert_awaited_once_with(event)
        assert key not in adapter._pending_messages
        h._clear_clarify_state()


class TestFollowUpWithoutEvent:
    @pytest.mark.asyncio
    async def test_a_leftover_steer_turn_is_internal(self, monkeypatch, tmp_path):
        from gateway.session import SessionSource as Source
        from gateway.session_context import (
            clear_session_vars,
            current_turn_is_internal,
            set_current_message_context,
            set_session_vars,
        )
        from tests.gateway.test_queued_native_image_session_key import (
            CaptureAdapter,
            CaptureQueuedNativeImageAgent,
            _make_runner,
        )

        markers = []

        class Agent(CaptureQueuedNativeImageAgent):
            calls = []

            def run_conversation(self, message, conversation_history=None, task_id=None):
                markers.append(current_turn_is_internal())
                result = super().run_conversation(message, conversation_history, task_id)
                if len(type(self).calls) == 1:
                    result["pending_steer"] = "steered follow-up"
                return result

        fake_dotenv = types.ModuleType("dotenv")
        fake_dotenv.load_dotenv = lambda *args, **kwargs: None
        monkeypatch.setitem(sys.modules, "dotenv", fake_dotenv)
        fake_run_agent = types.ModuleType("run_agent")
        fake_run_agent.AIAgent = Agent
        monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)
        gateway_run = importlib.import_module("gateway.run")
        monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})

        adapter = CaptureAdapter()
        runner = _make_runner(adapter)
        source = Source(platform=Platform.TELEGRAM, chat_id="chat-1", chat_type="dm")
        tokens = set_session_vars(platform="telegram", message_id="first-1")
        set_current_message_context("first-1", None, None)
        try:
            await runner._run_agent(
                message="first turn", context_prompt="", history=[], source=source,
                session_id="sess-steer-marker", session_key="agent:main:telegram:dm:chat-1",
            )
        finally:
            clear_session_vars(tokens)
        assert markers == [False, True]
