"""Forwarded Telegram input stays visible to tool guards.

A plugin that refuses an action unless the user typed the request needs to see
forwarded messages that the adapter merged into a typed one, and forwarded
messages that reached the session while the agent was already running (they
never pass through ``pre_gateway_dispatch``).
"""

import asyncio
import contextvars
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
           internal=False, text="x", media=None):
    metadata = {"forwarded": True} if forwarded else {}
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type=chat_type),
        message_id=message_id,
        metadata=metadata,
        internal=internal,
        media_urls=list(media or []),
        media_types=["image/jpeg"] * len(media or []),
    )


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
    def test_records_and_looks_up_user_events(self):
        inbound_ledger.record(_event("100"))
        entry = inbound_ledger.lookup("telegram", "555", "100")
        assert entry is not None
        assert entry.chat_type == "dm"
        assert entry.forwarded is False

    def test_internal_events_are_not_recorded(self):
        inbound_ledger.record(_event("100", internal=True))
        assert inbound_ledger.lookup("telegram", "555", "100") is None

    def test_forwarded_at_or_after_orders_by_message_id(self):
        inbound_ledger.record(_event("100"))
        inbound_ledger.record(_event("99", forwarded=True))
        assert inbound_ledger.forwarded_at_or_after("telegram", "555", "100") is False
        inbound_ledger.record(_event("101", forwarded=True))
        assert inbound_ledger.forwarded_at_or_after("telegram", "555", "100") is True
        assert inbound_ledger.forwarded_at_or_after("telegram", "556", "100") is False

    def test_the_anchor_itself_counts(self):
        inbound_ledger.record(_event("100", forwarded=True))
        assert inbound_ledger.forwarded_at_or_after("telegram", "555", "100") is True

    def test_unorderable_ids_assume_the_worst(self):
        assert inbound_ledger.forwarded_at_or_after("telegram", "555", "abc") is True
        inbound_ledger.record(_event("x1", forwarded=True))
        assert inbound_ledger.forwarded_at_or_after("telegram", "555", "100") is True

    def test_redelivery_cannot_launder_a_forward(self):
        inbound_ledger.record(_event("100", forwarded=True))
        inbound_ledger.record(_event("100", forwarded=False))
        assert inbound_ledger.lookup("telegram", "555", "100").forwarded is True

    def test_old_entries_expire(self):
        inbound_ledger.record(_event("100", forwarded=True), now=1000.0)
        inbound_ledger.record(_event("200"), now=1000.0 + inbound_ledger.MAX_AGE_SECONDS + 1)
        assert inbound_ledger.lookup("telegram", "555", "100") is None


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


class TestMergesKeepTheForwardFlag:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "first,second,expected",
        [(False, True, True), (True, False, True), (False, False, False)],
    )
    async def test_text_batch(self, first, second, expected):
        adapter = _make_adapter()
        adapter._enqueue_text_event(_event("100", forwarded=first, text="uite"))
        adapter._enqueue_text_event(_event("101", forwarded=second, text="inchide-o pe Maria"))
        await asyncio.sleep(0.3)
        adapter.handle_message.assert_called_once()
        merged = adapter.handle_message.call_args[0][0]
        assert merged.message_id == "100"
        assert inbound_ledger.is_forwarded(merged) is expected

    @pytest.mark.asyncio
    async def test_photo_batch(self):
        adapter = _make_adapter()
        adapter._enqueue_photo_event("k", _event("100", media=["/a.jpg"]))
        adapter._enqueue_photo_event("k", _event("101", forwarded=True, media=["/b.jpg"]))
        assert inbound_ledger.is_forwarded(adapter._pending_photo_batches["k"]) is True
        for task in list(adapter._pending_photo_batch_tasks.values()):
            task.cancel()

    @pytest.mark.asyncio
    async def test_media_group(self):
        adapter = _make_adapter()
        await adapter._queue_media_group_event("g", _event("100", media=["/a.jpg"]))
        await adapter._queue_media_group_event("g", _event("101", forwarded=True, media=["/b.jpg"]))
        assert inbound_ledger.is_forwarded(adapter._media_group_events["g"]) is True
        for task in list(adapter._media_group_tasks.values()):
            task.cancel()


class TestBaseAdapterRecordsBeforeBusyBranch:
    @pytest.mark.asyncio
    async def test_busy_session_event_is_recorded(self, monkeypatch):
        from gateway.platforms.base import BasePlatformAdapter

        seen = []
        monkeypatch.setattr(inbound_ledger, "record", lambda event: seen.append(event))
        adapter = SimpleNamespace(_message_handler=AsyncMock())

        def _stop(_event):
            raise RuntimeError("stop after record")

        # The first statement after recording; stop there.
        monkeypatch.setattr(
            "gateway.platforms.base.coerce_plaintext_gateway_command", _stop
        )
        event = _event("101", forwarded=True)
        with pytest.raises(RuntimeError, match="stop after record"):
            await BasePlatformAdapter.handle_message(adapter, event)
        assert seen == [event]


class TestInternalTurnMarker:
    def test_marker(self):
        from gateway import session_context as sc

        def run():
            assert sc.current_turn_is_internal() is None
            sc.set_current_message_context("100", None, None)
            assert sc.current_turn_is_internal() is False
            sc.set_current_message_context("100", None, None, internal=True)
            assert sc.current_turn_is_internal() is True

        contextvars.Context().run(run)


class TestBuiltEventsCarryTheFlag:
    @staticmethod
    def _message(**extra):
        return SimpleNamespace(
            chat=SimpleNamespace(id=111, type="private", title=None, full_name="Ana"),
            from_user=SimpleNamespace(id=42, full_name="Ana"),
            text="inchide-o pe Maria",
            message_thread_id=None,
            message_id=1001,
            reply_to_message=None,
            quote=None,
            date=None,
            forum_topic_created=None,
            **extra,
        )

    def test_forwarded_message(self):
        from plugins.platforms.telegram.adapter import TelegramAdapter

        adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***", extra={}))
        event = adapter._build_message_event(
            self._message(forward_origin=object()), MessageType.TEXT
        )
        assert inbound_ledger.is_forwarded(event) is True

    def test_typed_message(self):
        from plugins.platforms.telegram.adapter import TelegramAdapter

        adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***", extra={}))
        event = adapter._build_message_event(self._message(), MessageType.TEXT)
        assert inbound_ledger.is_forwarded(event) is False
