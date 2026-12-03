import logging
from typing import Any
logger = logging.getLogger("cron.scheduler")


def _cron_job_origin_log_suffix(job: dict) -> str:
    """Secret-free provenance suffix (origin platform/chat/source-IP fields) for security warnings
    about a bad stored ``context_from`` reference, where no live request object exists."""
    origin = job.get("origin")
    if not isinstance(origin, dict):
        return ""
    fields = []
    for key in ("platform", "chat_id", "thread_id", "source_ip", "remote", "forwarded_for"):
        value = origin.get(key)
        if value is None:
            continue
        text = str(value).replace("\r", " ").replace("\n", " ").strip()
        if text:
            fields.append(f"origin_{key}={text[:200]!r}")
    return " " + " ".join(fields) if fields else ""


def _emit_gateway_message_delivered(
    job: dict,
    *,
    platform: str,
    chat_id: Any,
    thread_id: Any,
    message_id: Any,
) -> None:
    '''Emit the confirmed Telegram cron-delivery observer, best-effort.'''
    platform = str(platform).lower()
    if platform != "telegram" or message_id in (None, ""):
        return
    try:
        from hermes_cli.plugins import has_hook, invoke_hook
        if not has_hook("gateway_message_delivered"):
            return
        execution_id = job.get("execution_id")
        job_id = job.get("id")
        if not execution_id or not job_id or chat_id is None:
            return
        invoke_hook(
            "gateway_message_delivered",
            source="cron",
            execution_id=str(execution_id),
            job_id=str(job_id),
            platform=platform,
            chat_id=str(chat_id),
            thread_id=str(thread_id) if thread_id is not None else None,
            message_id=str(message_id),
        )
    except Exception:
        logger.debug("gateway_message_delivered hook failed", exc_info=True)

