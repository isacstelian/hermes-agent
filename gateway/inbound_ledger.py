"""Ledger of recent inbound user messages, for plugins that gate tools on them.

Plugins that must refuse an action unless the user typed the request themselves
(for example: "a forwarded Telegram message never closes an account") need to
know two things that ``pre_gateway_dispatch`` alone cannot tell them:

* whether the triggering message, or any message merged into it by the
  adapter's text/photo/album batching, was forwarded; and
* whether a forwarded message reached the session while the agent was already
  running. Those events are injected into the running turn (interrupt / steer)
  or queued as a follow-up, and never pass through ``pre_gateway_dispatch``.

``BasePlatformAdapter.handle_message`` records every non-internal inbound event
here before any busy-session branching, so this ledger sees all of them.
Adapters mark forwarded input with ``event.metadata["forwarded"] = True`` and
must OR that flag when they merge events.

The ledger is in-memory, bounded and process-local. It stores no message text.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

MAX_ENTRIES = 5000
MAX_AGE_SECONDS = 24 * 60 * 60

FORWARDED_KEY = "forwarded"


@dataclass(frozen=True)
class InboundEntry:
    platform: str
    chat_id: str
    message_id: str
    chat_type: str
    forwarded: bool
    seen_at: float


_lock = threading.Lock()
_entries: "OrderedDict[tuple[str, str, str], InboundEntry]" = OrderedDict()


def is_forwarded(event: Any) -> bool:
    metadata = getattr(event, "metadata", None)
    return bool(isinstance(metadata, dict) and metadata.get(FORWARDED_KEY))


def merge_forwarded(existing: Any, incoming: Any) -> None:
    """Carry the forwarded flag onto ``existing`` when merging ``incoming`` into it."""

    if not is_forwarded(incoming):
        return
    metadata = getattr(existing, "metadata", None)
    if not isinstance(metadata, dict):
        metadata = {}
        existing.metadata = metadata
    metadata[FORWARDED_KEY] = True


def _platform_value(source: Any) -> str:
    platform = getattr(source, "platform", None)
    return str(getattr(platform, "value", None) or platform or "")


def record(event: Any, *, now: Optional[float] = None) -> None:
    """Remember one inbound user event. Internal/system events are ignored."""

    if getattr(event, "internal", False):
        return
    source = getattr(event, "source", None)
    platform = _platform_value(source)
    chat_id = str(getattr(source, "chat_id", "") or "")
    message_id = str(getattr(event, "message_id", "") or "")
    if not platform or not chat_id or not message_id:
        return
    stamp = time.time() if now is None else now
    entry = InboundEntry(
        platform=platform,
        chat_id=chat_id,
        message_id=message_id,
        chat_type=str(getattr(source, "chat_type", "") or ""),
        forwarded=is_forwarded(event),
        seen_at=stamp,
    )
    key = (platform, chat_id, message_id)
    with _lock:
        previous = _entries.get(key)
        if previous is not None and previous.forwarded and not entry.forwarded:
            # An edit or a re-delivery must not launder a forwarded message.
            entry = InboundEntry(**{**entry.__dict__, "forwarded": True})
        _entries[key] = entry
        _entries.move_to_end(key)
        while len(_entries) > MAX_ENTRIES:
            _entries.popitem(last=False)
        while _entries:
            oldest = next(iter(_entries.values()))
            if stamp - oldest.seen_at <= MAX_AGE_SECONDS:
                break
            _entries.popitem(last=False)


def lookup(platform: str, chat_id: str, message_id: str) -> Optional[InboundEntry]:
    with _lock:
        return _entries.get((str(platform), str(chat_id), str(message_id)))


def forwarded_at_or_after(platform: str, chat_id: str, message_id: str) -> bool:
    """True when a forwarded message reached this chat at or after ``message_id``.

    Message ids are compared as integers (Telegram ids grow within a chat). An
    id that is not an integer makes the answer True: the caller cannot order
    the messages, so it must assume the worst.
    """

    try:
        anchor = int(str(message_id))
    except (TypeError, ValueError):
        return True
    with _lock:
        candidates = [
            entry
            for (plat, chat, _), entry in _entries.items()
            if plat == str(platform) and chat == str(chat_id) and entry.forwarded
        ]
    for entry in candidates:
        try:
            if int(entry.message_id) >= anchor:
                return True
        except (TypeError, ValueError):
            return True
    return False


def clear() -> None:
    """Tests only."""

    with _lock:
        _entries.clear()
