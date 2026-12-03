"""Cache incoming attachments using the owning adapter's SDK/cache namespace."""
from __future__ import annotations
from typing import TYPE_CHECKING, Any, Optional
from gateway.platforms import base

if TYPE_CHECKING:
    from telegram import Message
    from gateway.platforms.base import MessageEvent

async def _surface_media_cache_failure(
    self, runtime, msg: Message, event: MessageEvent, kind: str, exc: Exception, display_name: Optional[str] = None) -> None:
    """Surface a failed media download to BOTH the user (reply asking to retry) and the agent (observed
    note) — otherwise the turn dispatches silently with empty media_urls.

    This (1) replies to the user in Telegram so they know to retry, and (2) appends an agent-visible
    notice to event.text via the existing observed-note channel so the agent knows an attachment was
    attempted and failed — never a silent empty turn. No new event fields (the structured-event refactor
    is out of scope per #23045).
    """
    if pending := getattr(event, "_magic_media_retry", None):
        arrived, retry = pending
        retry_kind = next((name for name in ("photo", "voice", "audio", "video", "document") if getattr(msg, name, None)), "document")
        if self._defer_media_failure(msg, event, retry_kind, exc, arrived, retry):
            raise runtime.DeferredMedia()

    # Inbound media fails before handle_message binds the routed profile.
    with self._media_delivery_scope(event.source):
        named = runtime.t("platform.telegram.media.named_suffix", name=display_name) if display_name else ""
        # ``kind`` is the English label the agent-visible note below keeps; the chat reply is localized.
        notice = self.warning_text(runtime.t(
            "platform.telegram.media.download_failed",
            kind=runtime.t(runtime._MEDIA_KIND_KEYS[kind]) if kind in runtime._MEDIA_KIND_KEYS else kind,
            name=named, error=exc.__class__.__name__))
        if notice:
            try:
                self._accept_update()
                await msg.reply_text(notice)
            except Exception as reply_err:
                runtime.logger.warning("[Telegram] Failed to notify user about %s cache failure: %s", kind, reply_err, exc_info=True)
        # The agent-visible note is execution evidence, not a channel diagnostic; it stays in both modes.
        event.text = self._append_observed_note(
            event.text,
            f"[The user attempted to send a {kind}{named} but it could not be downloaded ({exc.__class__.__name__}); they have been asked to retry.]"
            if notice else f"[The user attempted to send a {kind}{named} but it could not be downloaded.]",
        )


async def _cache_inbound_av(self, runtime, msg, event: MessageEvent, source: Any, label: str, kind: str, ext: str, mime: str) -> None:
    """Download a voice/audio/video attachment into the local cache. An oversized one only gets a note:
    the caller's tail dispatches the event, so an album item still joins its album's turn."""
    try:
        name = getattr(source, "file_name", None)
        allowed, note = self._telegram_media_size_allowed(source, f"{label} '{name}'" if isinstance(name, str) and name else label)
        if not allowed:
            self._note_instead_of_media(event, note or "")
            runtime.logger.info("[Telegram] Skipped oversized user %s (size=%s)", kind, getattr(source, "file_size", None))
            return
        file_obj, data = await runtime.fetch_current_media(self, source, f"user {kind}", runtime.local_root(self))
        if kind == "video":
            ext = self._ext_from_path(getattr(file_obj, "file_path", None), runtime.SUPPORTED_VIDEO_TYPES, ext)
            cached_path = await runtime.cache_video_from_bytes_async(bytes(data), ext=ext)
            mime = runtime.SUPPORTED_VIDEO_TYPES.get(ext, "video/mp4")
        else:
            cached_path = await runtime.cache_audio_from_bytes_async(bytes(data), ext=ext)
        event.media_urls = [cached_path]
        event.media_types = [mime]
        runtime.logger.info("[Telegram] Cached user %s at %s", kind, cached_path)
    except Exception as e:  # health: allow BLE001 -- SDK boundary reports a sanitized error; traceback URLs can carry bot tokens
        runtime.logger.warning("[Telegram] Failed to cache %s: %s", kind, runtime._redact_telegram_error_text(e))
        await self._surface_media_cache_failure(msg, event, label, e)


async def _cache_inbound_document(self, runtime, msg, event: MessageEvent) -> bool:
    """Cache a document attachment (image → photo path, video, else generic media + text injection).
    Returns True when the event was already routed (image documents), so the caller must return."""
    doc = msg.document
    try:
        original_filename = doc.file_name or ""
        ext = runtime.os.path.splitext(original_filename)[1].lower() if original_filename else ""
        doc_mime = (doc.mime_type or "").lower()  # some clients send "IMAGE/PNG"
        if not ext and doc_mime:
            ext = runtime._TELEGRAM_IMAGE_MIME_TO_EXT.get(doc_mime, "")
            if not ext:
                ext = {v: k for k, v in runtime.SUPPORTED_DOCUMENT_TYPES.items()}.get(doc_mime, "")
        display = original_filename or doc_mime or ext or 'unknown'
        # Size check before the image branch so image documents can't bypass the limit.
        if not doc.file_size or doc.file_size > self._max_doc_bytes:
            runtime.logger.info("[Telegram] Document too large: %s bytes", doc.file_size)
            return self._note_instead_of_media(
                event, f"Document '{display}' is too large or its size could not be verified. Maximum: {self._max_doc_bytes // (1024 * 1024)} MB.")
        # Screenshots/photos sent as documents take the image cache + batching path.
        if runtime.is_image_document(doc) or ext in runtime._TELEGRAM_IMAGE_EXTENSIONS:
            _, image_bytes = await runtime.fetch_current_media(self, doc, "image document", runtime.local_root(self))
            image_ext = ext if ext in runtime._TELEGRAM_IMAGE_EXTENSIONS else runtime._TELEGRAM_IMAGE_MIME_TO_EXT.get(doc_mime, ".jpg")
            try:
                cached_path = await runtime.cache_image_from_bytes_async(bytes(image_bytes), ext=image_ext)
            except ValueError as e:
                runtime.logger.warning("[Telegram] Failed to cache image document: %s", runtime._redact_telegram_error_text(e), exc_info=True)
                return self._note_instead_of_media(event, f"Image document '{display}' could not be read as an image.")
            self._set_cached_media(
                event, cached_path, doc_mime if doc_mime.startswith(
                    "image/"
                ) else runtime._TELEGRAM_IMAGE_EXT_TO_MIME.get(image_ext, "image/jpeg"),
                runtime.MessageType.PHOTO, "[Telegram] Cached user image-document at %s")
            self._note_media_retry_delivery(event, getattr(event, "_magic_media_retry", (None, None))[1])
            await self._route_photo_event(msg, event)
            return True
        if not ext and doc.mime_type:
            ext = {v: k for k, v in runtime.SUPPORTED_VIDEO_TYPES.items()}.get(doc.mime_type, "")
        if not ext and doc.mime_type:
            # .jpg and .jpeg both map to image/jpeg; keep the first ext seen.
            image_mime_to_ext: dict[str, str] = {}
            for _ext, _mime in runtime.SUPPORTED_IMAGE_DOCUMENT_TYPES.items():
                image_mime_to_ext.setdefault(_mime, _ext)
            ext = image_mime_to_ext.get(doc.mime_type, "")
        if ext in runtime.SUPPORTED_VIDEO_TYPES:
            _, video_bytes = await runtime.fetch_current_media(self, doc, "video document", runtime.local_root(self))
            self._set_cached_media(
                event, await runtime.cache_video_from_bytes_async(bytes(video_bytes), ext=ext), runtime.SUPPORTED_VIDEO_TYPES[ext], runtime.MessageType.VIDEO,
                "[Telegram] Cached user video document at %s")
            return False  # the caller's tail dispatches (album queue for an album item)
        # Any file type is accepted (authorization is the gate, not the extension); unknown types get
        # application/octet-stream. Image documents already returned above.
        _, raw_bytes = await runtime.fetch_current_media(self, doc, "document", runtime.local_root(self))
        cached = await base.cache_media_bytes_async(raw_bytes, filename=original_filename or f"document{ext or '.bin'}", mime_type=doc_mime)
        if cached is None:
            return self._note_instead_of_media(event, f"Document '{display}' could not be cached.")
        event.media_urls = [cached.path]
        event.media_types = [cached.media_type]
        event.media_text_inlined = [False]  # flipped below once the text is actually injected
        if cached.kind == "audio":
            event.message_type = runtime.MessageType.AUDIO
        runtime.logger.info("[Telegram] Cached user %s at %s (%s)", cached.kind, cached.path, cached.media_type)
        # Inject text-readable content (≤100 KB); gate on extension/MIME, not a blind UTF-8 decode (PDF/zip/docx
        # have ASCII headers). Text under a /command caption stays path-only: the command must lead to parse.
        MAX_TEXT_INJECT_BYTES = 100 * 1024
        _is_text = (ext in runtime._TEXT_INJECT_EXTENSIONS or (doc_mime or "").startswith("text/")) and not runtime.caption_is_command(event.text)
        if _is_text and len(raw_bytes) <= MAX_TEXT_INJECT_BYTES:
            try:
                text_content = raw_bytes.decode("utf-8")
                display_name = runtime.re.sub(r'[^\w.\- ]', '_', original_filename or f"document{ext or '.txt'}")
                runtime.inline_item_text(event, f"[Content of {display_name}]:\n{text_content}")
            except UnicodeDecodeError:
                pass  # binary — agent has the cached path
    except Exception as e:  # health: allow BLE001 -- SDK boundary reports a sanitized error; traceback URLs can carry bot tokens
        runtime.logger.warning("[Telegram] Failed to cache document: %s", runtime._redact_telegram_error_text(e))
        await self._surface_media_cache_failure(msg, event, "attachment", e, display_name=getattr(doc, "file_name", None) or None)
    return False
