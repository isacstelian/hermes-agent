"""One Romanian reply for a failed turn the person on Telegram cannot act on.

When the AI provider cannot answer (credits exhausted, a broken response, a safety-filter refusal) the
turn's final answer is English provider copy with the raw provider text attached. A Telegram chat gets
this one sentence pair instead; the raw text stays in the gateway log. Every other surface and every other
failure keeps the text the agent built.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

from gateway.config import Platform

logger = logging.getLogger(__name__)

# The wording is the owner's (isacstelian/magic-csuite#1179): a wording change is an edit of this constant.
TELEGRAM_PROVIDER_FAILURE_REPLY_RO = (
    "Îmi pare rău, am o problemă tehnică și n-am putut să-ți răspund.\n\n"
    "Te rog să-mi scrii din nou mai târziu."
)

# ``failure_reason`` the loop stamps on a terminal result: ``billing`` (agent/conversation_loop.py
# ``_billing_terminal_label``), ``content_policy_blocked`` (``content_policy_copy``) and ``invalid_response``
# (agent/turn_response_check.py).
_PROVIDER_FAILURE_REASONS = frozenset({"billing", "content_policy_blocked", "invalid_response"})

# An invalid HTTP-200 body that embeds a provider error code is stamped with that code's reason (429 ->
# ``rate_limit``), so the ``error`` the same site writes (agent/turn_response_check.py) is the marker.
_INVALID_RESPONSE_ERROR_PREFIXES = ("Invalid API response after ",)

_RAW_LOG_LIMIT = 2000


def is_replaced_provider_failure(agent_result: Mapping[str, Any]) -> bool:
    """True for a failed turn that ended on one of the three provider failures above.

    A usage-window refusal is also stamped ``billing``, but it names its own limit and reset, so it keeps
    its text (``usage_window_message`` marks it)."""
    if not agent_result.get("failed") or agent_result.get("usage_window_message"):
        return False
    if str(agent_result.get("failure_reason") or "") in _PROVIDER_FAILURE_REASONS:
        return True
    return str(agent_result.get("error") or "").startswith(_INVALID_RESPONSE_ERROR_PREFIXES)


def telegram_provider_failure_reply(
    platform: Any, agent_result: Mapping[str, Any], text: str, *, chat_id: Any = None,
    raw: Any = None,
) -> str:
    """``text`` unchanged, or the Romanian reply when a Telegram turn failed on a provider failure.

    The raw provider text (``raw``, else ``text``) goes to the log first, redacted like every chat egress."""
    if platform != Platform.TELEGRAM or not text or not is_replaced_provider_failure(agent_result):
        return text
    from agent.redact_phone_policy import redact_for_chat_egress

    shown = redact_for_chat_egress(str(raw if raw is not None else text))[:_RAW_LOG_LIMIT]
    logger.warning(
        "Telegram provider failure answered with the fixed Romanian reply: chat=%s reason=%s raw=%r",
        chat_id or "unknown", agent_result.get("failure_reason") or "unknown", shown,
    )
    return TELEGRAM_PROVIDER_FAILURE_REPLY_RO
