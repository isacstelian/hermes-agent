"""Romanian recovery replies for selected Telegram turn failures.

When the AI provider cannot answer (credits exhausted, a broken response, a safety-filter refusal) the
turn's final answer is English provider copy with the raw provider text attached. A Telegram chat gets
this one sentence pair instead; the raw text stays in the gateway log. Every other surface and every other
failure keeps the text the agent built, except for a stopped session lease.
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

TELEGRAM_TURN_LEASE_FAILURE_REPLY_RO = (
    "M-am oprit ca să păstrez istoricul conversației. "
    "Așteaptă puțin, apoi cere-mi să continui de unde am rămas."
)

# ``failure_reason`` stamped by ``_billing_failure_result`` and the max-retries result in
# agent/conversation_loop.py (the text ``_billing_terminal_label`` builds).
_PROVIDER_FAILURE_REASONS = frozenset({"billing"})

# The two other cases carry no ``failure_reason`` on this line, so the ``error`` the loop writes is the marker:
# ``_content_policy_blocked_result`` (both the safety refusal and the provider's moderation error) and the
# invalid-response give-up (``Invalid API response after N retries: ...``), both in agent/conversation_loop.py.
_PROVIDER_FAILURE_ERROR_PREFIXES = ("content_policy_blocked: ", "Invalid API response after ")

_RAW_LOG_LIMIT = 2000


def is_replaced_provider_failure(agent_result: Mapping[str, Any]) -> bool:
    """True for a failed turn that ended on one of the three provider failures above."""
    if not agent_result.get("failed"):
        return False
    if str(agent_result.get("failure_reason") or "") in _PROVIDER_FAILURE_REASONS:
        return True
    return str(agent_result.get("error") or "").startswith(_PROVIDER_FAILURE_ERROR_PREFIXES)


def telegram_turn_failure_reply(
    platform: Any, agent_result: Mapping[str, Any], text: str, *, chat_id: Any = None,
    raw: Any = None,
) -> str:
    """Replace supported Telegram failure replies and log redacted provider diagnostics."""
    if platform != Platform.TELEGRAM or not text:
        return text
    if (
        agent_result.get("failed")
        and agent_result.get("failure_reason") == "session_persistence_failed:turn_lease"
    ):
        return TELEGRAM_TURN_LEASE_FAILURE_REPLY_RO
    if not is_replaced_provider_failure(agent_result):
        return text
    from gateway.run import _redact_gateway_user_facing_secrets

    shown = _redact_gateway_user_facing_secrets(str(raw if raw is not None else text))[:_RAW_LOG_LIMIT]
    logger.warning(
        "Telegram provider failure answered with the fixed Romanian reply: chat=%s reason=%s raw=%r",
        chat_id or "unknown", agent_result.get("failure_reason") or "unknown", shown,
    )
    return TELEGRAM_PROVIDER_FAILURE_REPLY_RO
