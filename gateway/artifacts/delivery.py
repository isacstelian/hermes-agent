"""Keep the source sandbox alive through final extraction, including first-turn creation."""
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar

_task_id = ContextVar("artifact_delivery_task_id", default="")


def current_task_id():
    return _task_id.get()


def task_id_for_event(adapter, event, session_key):
    pinned = getattr(event, "_artifact_task_id", None)
    if isinstance(pinned, str) and pinned:
        return pinned
    held = getattr(event, "_artifact_delivery_lease", None)
    if held is not None and isinstance(getattr(held, "task_id", None), str) and held.task_id != session_key:
        return held.task_id
    store = getattr(adapter, "_session_store", None) or getattr(adapter, "session_store", None)
    peek = getattr(store, "peek_session_id", None)
    value = peek(session_key) if callable(peek) else None
    return value if isinstance(value, str) and value else session_key


@contextmanager
def task_scope(task_id):
    token = _task_id.set(task_id)
    try:
        yield
    finally:
        _task_id.reset(token)


class DeliveryLease:
    def __init__(self, adapter, event, session_key):
        self.adapter, self.event, self.session_key = adapter, event, session_key
        self.lease = None
        self.task_id = ""
        from gateway.media_fetch import _backend_name
        with adapter._media_delivery_scope(event.source):
            if _backend_name() != "local":
                self.rebind(task_id_for_event(adapter, event, session_key))

    def rebind(self, task_id):
        if task_id == self.task_id:
            return
        from gateway.media_fetch import acquire_media_delivery_lease
        with self.adapter._media_delivery_scope(self.event.source):
            replacement = acquire_media_delivery_lease(task_id)
        previous, self.lease = self.lease, replacement
        self.task_id = task_id
        if previous is not None:
            previous.release()

    def release(self):
        if self.lease is not None:
            self.lease.release()
            self.lease = None


def format_drop_notice(dropped):
    lines = []
    for row in dropped[:5]:
        name = row["path"].replace("\\", "/").rsplit("/", 1)[-1]
        detail = row.get("detail") or row["reason"]
        detail = detail.replace(row["path"], name)
        detail = {
            "denied by the delivery policy": "accesul la fișier nu este permis",
            "not found on this host": "fișierul nu mai este disponibil",
            "upload failed": "încărcarea nu a reușit",
        }.get(detail, detail)
        lines.append(f"Nu am putut trimite fișierul „{name}”: {detail}.")
    if len(dropped) > 5:
        lines.append(f"Nici alte {len(dropped) - 5} fișiere nu au fost trimise.")
    return "\n".join(lines)


def batch_failed(result):
    if result is None:
        return False  # legacy adapters have no verdict
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    if raw.get("refused"):
        return False
    deferred = set(raw.get("deferred") or ())
    failures = [row for row in raw.get("failed", ()) if row[0] not in deferred]
    return bool(failures) or (not result.success and not raw.get("ambiguous") and not deferred)


async def notify_batch_failure(adapter, chat_id, metadata):
    content = "Nu am putut trimite poza atașată. Îmi poți cere să încerc din nou."
    await adapter.send(chat_id=chat_id, content=content, metadata=metadata)


@contextmanager
def stream_media_scope(runner, event):
    resolver = getattr(runner, "_agent_task_id_for_source", None)
    task_id = getattr(event, "_artifact_task_id", None)
    if not task_id and callable(resolver):
        task_id = resolver(event.source)
    with task_scope(task_id or ""):
        yield


async def stage_background_prompt(prompt, media_urls, task_id, stager):
    if media_urls:
        failures = await asyncio.to_thread(stager, list(media_urls), task_id)
        if failures:
            names = ", ".join(name for name, _ in failures[:3])
            prompt = f"[Attachment staging failed for {names}; those files are unavailable.]\n\n" + prompt
    return prompt


@contextmanager
def event_task_scope(adapter, event, session_key):
    from gateway.media_fetch import _backend_name
    task_id = task_id_for_event(adapter, event, session_key) if _backend_name() != "local" else ""
    with task_scope(task_id):
        yield
