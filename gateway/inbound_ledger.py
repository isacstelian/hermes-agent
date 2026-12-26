"""Ledger of recent inbound user messages, for plugins that gate tools on them.

A plugin that must refuse an action unless the user typed the request in one
plain message (for example: "a forwarded Telegram message never closes an
account") needs to know, for the message that started the current turn:

* whether it was forwarded, quoted a forwarded message, or had other messages
  merged into it by the adapter's text/photo/album batching;
* whether it was a gateway command (``/retry`` replays an older message);
* whether it arrived while the agent was already busy for that session (then
  it was injected into a running turn, steered, or queued and possibly merged
  with other busy messages);
* whether anything else reached the same chat after it, while the turn ran;
* what reached the chat just before it.

``BasePlatformAdapter.handle_message`` records every non-internal inbound event
here, before any busy-session branching, so every message the model can see
was recorded first. Adapters mark ``event.metadata`` with ``forwarded``,
``reply_to_forwarded`` and ``merged`` (see ``note_merge``).

The ledger is in-memory, bounded and process-local, and stores no text. If
recording ever fails, ``degraded()`` stays True for an hour so a guard can fail
closed instead of trusting an incomplete ledger.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Optional

logger = logging.getLogger(__name__)

MAX_ENTRIES = 5000
MAX_AGE_SECONDS = 24 * 60 * 60
DEGRADED_SECONDS = 60 * 60

FORWARDED_KEY = "forwarded"
REPLY_TO_FORWARDED_KEY = "reply_to_forwarded"
MERGED_KEY = "merged"


@dataclass(frozen=True)
class InboundEntry:
    platform: str
    chat_id: str
    message_id: str
    chat_type: str
    forwarded: bool
    reply_to_forwarded: bool
    merged: bool
    command: bool
    busy: bool
    seq: int
    seen_at: float
    # time.monotonic() at record time: windows measured on it survive a wall
    # clock that jumps (NTP step, manual change).
    seen_monotonic: float


_lock = threading.Lock()
_entries: "OrderedDict[tuple[str, str, str], InboundEntry]" = OrderedDict()
_seq = itertools.count(1)
_degraded_at: Optional[float] = None
_degraded_monotonic: Optional[float] = None


def _flag(event: Any, key: str) -> bool:
    metadata = getattr(event, "metadata", None)
    return bool(isinstance(metadata, dict) and metadata.get(key))


def is_forwarded(event: Any) -> bool:
    return _flag(event, FORWARDED_KEY)


def note_merge(existing: Any, incoming: Any) -> None:
    """Call when an adapter merges ``incoming`` into ``existing``.

    Marks ``existing`` as merged and carries over the forwarded flags. A
    forwarded part also takes gateway control away from the merged event.
    """

    metadata = getattr(existing, "metadata", None)
    if not isinstance(metadata, dict):
        metadata = {}
        existing.metadata = metadata
    metadata[MERGED_KEY] = True
    for key in (FORWARDED_KEY, REPLY_TO_FORWARDED_KEY):
        if _flag(incoming, key):
            metadata[key] = True
    if not getattr(incoming, "allow_gateway_control", True):
        existing.allow_gateway_control = False


def _platform_value(source: Any) -> str:
    platform = getattr(source, "platform", None)
    return str(getattr(platform, "value", None) or platform or "")


def _is_command(event: Any) -> bool:
    is_command = getattr(event, "is_command", None)
    if callable(is_command):
        return bool(is_command())
    return str(getattr(event, "text", "") or "").lstrip().startswith("/")


def record(
    event: Any,
    *,
    busy: bool,
    now: Optional[float] = None,
    monotonic_now: Optional[float] = None,
) -> None:
    """Remember one inbound user event. Internal/system events are ignored.

    Never raises: a failure marks the ledger degraded instead.
    """

    global _degraded_at, _degraded_monotonic
    try:
        if getattr(event, "internal", False):
            return
        source = getattr(event, "source", None)
        platform = _platform_value(source)
        chat_id = str(getattr(source, "chat_id", "") or "")
        message_id = str(getattr(event, "message_id", "") or "")
        if not platform or not chat_id:
            return
        stamp = time.time() if now is None else now
        entry = InboundEntry(
            platform=platform,
            chat_id=chat_id,
            message_id=message_id,
            chat_type=str(getattr(source, "chat_type", "") or ""),
            forwarded=is_forwarded(event),
            reply_to_forwarded=_flag(event, REPLY_TO_FORWARDED_KEY),
            merged=_flag(event, MERGED_KEY),
            command=_is_command(event),
            busy=bool(busy),
            seq=next(_seq),
            seen_at=stamp,
            seen_monotonic=time.monotonic() if monotonic_now is None else monotonic_now,
        )
        # Events without an id still count as "something arrived" for the chat.
        key = (platform, chat_id, message_id or f"no-id-{entry.seq}")
        with _lock:
            previous = _entries.get(key)
            if previous is not None:
                # An edit or a re-delivery must not launder an earlier flag.
                entry = replace(
                    entry,
                    forwarded=entry.forwarded or previous.forwarded,
                    reply_to_forwarded=entry.reply_to_forwarded or previous.reply_to_forwarded,
                    merged=entry.merged or previous.merged,
                    command=entry.command or previous.command,
                    busy=entry.busy or previous.busy,
                )
            _entries.pop(key, None)
            _entries[key] = entry
            while len(_entries) > MAX_ENTRIES:
                _entries.popitem(last=False)
            while _entries:
                oldest = next(iter(_entries.values()))
                # Monotonic, like every window a guard measures: a wall clock
                # that jumps a day ahead must not evict a recent forward.
                if entry.seen_monotonic - oldest.seen_monotonic <= MAX_AGE_SECONDS:
                    break
                _entries.popitem(last=False)
    except Exception:  # noqa: BLE001 - the ledger must never break dispatch
        _degraded_at = time.time() if now is None else now
        _degraded_monotonic = time.monotonic() if monotonic_now is None else monotonic_now
        logger.warning("inbound ledger: record failed; guards fail closed", exc_info=True)


def degraded(*, now: Optional[float] = None, monotonic_now: Optional[float] = None) -> bool:
    """True for an hour after a failed record, by either clock (a jump in one
    of them cannot end it early)."""

    if _degraded_at is None or _degraded_monotonic is None:
        return False
    stamp = time.time() if now is None else now
    mono = time.monotonic() if monotonic_now is None else monotonic_now
    return (
        stamp - _degraded_at <= DEGRADED_SECONDS
        or mono - _degraded_monotonic <= DEGRADED_SECONDS
    )


def lookup(platform: str, chat_id: str, message_id: str) -> Optional[InboundEntry]:
    if not message_id:
        return None
    with _lock:
        return _entries.get((str(platform), str(chat_id), str(message_id)))


def arrived_after(entry: InboundEntry) -> bool:
    """True when anything else reached ``entry``'s chat after ``entry``."""

    with _lock:
        return any(
            other.seq > entry.seq
            for (plat, chat, _), other in _entries.items()
            if plat == entry.platform and chat == entry.chat_id
        )


def previous(entry: InboundEntry) -> Optional[InboundEntry]:
    """The message that reached ``entry``'s chat just before it, if remembered."""

    best: Optional[InboundEntry] = None
    with _lock:
        for (plat, chat, _), other in _entries.items():
            if plat != entry.platform or chat != entry.chat_id or other.seq >= entry.seq:
                continue
            if best is None or other.seq > best.seq:
                best = other
    return best


def clear() -> None:
    """Tests only."""

    global _degraded_at, _degraded_monotonic
    with _lock:
        _entries.clear()
    _degraded_at = None
    _degraded_monotonic = None
