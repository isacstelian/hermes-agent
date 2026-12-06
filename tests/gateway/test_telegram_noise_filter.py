"""Gateway noise/secret filtering across chat surfaces (Telegram + siblings)."""

import pytest

from agent.conversation_compression import (
    CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE,
    ROUTINE_COMPRESSION_STATUS_SAMPLES,
)
from gateway.config import Platform
from gateway.run import (
    _prepare_gateway_status_message,
    _sanitize_gateway_final_response,
)

# Every human-facing chat surface that must receive noise-filtered,
# secret-redacted, provider-error-sanitized output (not just Telegram).
# The filtering functions under test (_prepare_gateway_status_message /
# _sanitize_gateway_final_response) are platform-agnostic shared logic in
# gateway.run — a representative platform subset is sufficient; per-platform
# copies were near-duplicate parametrizations.
CHAT_PLATFORMS = [
    "telegram",
    "slack",
    "feishu",
]

NOISY_STATUS_MESSAGES = [
    "🗜️ Preflight compression check before sending...",
    (
        "📦 Pre-API compression: ~123,456 tokens near the context/output limit. "
        "Compacting before the next model call."
    ),
    "🗜️ Compacting context — summarizing earlier conversation so I can continue...",
    "💤 Resumed after 3600s idle — compacting ~120,000 tokens before continuing.",
    "⚠️  Session compressed 12 times — accuracy may degrade. Consider /new to start fresh.",
    "⚠ Compression summary failed: upstream error. Inserted a fallback context marker.",
    "⏱️ Rate limited. Waiting 30.0s (attempt 2/3)...",
    "⏳ Retrying in 4.2s (attempt 1/3)...",
    # Buffered overflow/attempt-cap retry chatter (replayed on retry exhaustion).
    "🗜️ Context too large (~250,000 tokens) — compressing (1/3)...",
    "🗜️ Compressed 30 → 12 messages, retrying...",
    "🗜️ Compressed ~250,000 → ~120,000 tokens, retrying...",
    "🗜️ Context reduced to 120,000 tokens (was 250,000), retrying...",
    # Post-#69332 auto-lower wording + aux-provider/lock chatter.
    (
        "⚠ Compression model small (openrouter) context is 32,000 tokens, but "
        "the main model big (anthropic)'s compression threshold was 100,000 "
        "tokens. Auto-lowered this session's threshold to 30,000 tokens so "
        "compression can run."
    ),
    (
        "⚠ Configured auxiliary compression provider 'openai' is unavailable — "
        "context compression will drop middle turns without a summary. Check "
        "auxiliary.compression in config.yaml and reauthenticate that provider."
    ),
    (
        "⚠ Skipping concurrent compression — another path is already "
        "compressing this session. Will retry after it finishes."
    ),
]

# Messages that must NEVER be swallowed by the compression-noise filter:
# deliberate carve-outs from routine-compression silence — manual /compress
# feedback (manual_compression_feedback.py headlines) and abort/failure
# notices that require user action.
VISIBLE_COMPRESSION_MESSAGES = [
    "Compressed: 30 → 12 messages",
    "Compression aborted: 30 messages preserved",
    "Compressed with fallback: 30 → 12 messages",
    "No changes from compression: 30 messages",
    (
        "⚠ Compression aborted: auth failure. No messages were dropped — "
        "conversation continues unchanged. Run /compress to retry, or /new "
        "to start a fresh session."
    ),
    (
        "⚠ Compression returned an empty transcript. No session split was "
        "performed; conversation continues unchanged."
    ),
    # Manual /compress lock-skip feedback (issue #57631): both the
    # confirmed-holder and unconfirmed-acquire wordings must reach the user.
    (
        "⏳ Compression already in progress for this session "
        "(holder: pid=12345:tid=7:agent=1:nonce=ab). Please wait for it to "
        "finish."
    ),
    (
        "⏳ Compression skipped: could not acquire this session's "
        "compression lock. Another compression may still be running, or "
        "the lock check failed — try again shortly."
    ),
    # Blocked-overflow warning (#62625/#62708): the context is over the
    # compression threshold but compression is blocked (summary-LLM cooldown
    # or the anti-thrash breaker). FAILURE-CLASS — must reach chat users so
    # they can /new or /compress before the session dies at the hard token
    # limit. Formatted from the SAME template the emit site uses, so a
    # rewording that drifts into the noise regex fails here.
    CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE.format(
        tokens=85_000, threshold=72_000, reason="cooldown:30"
    ),
    CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE.format(
        tokens=85_000, threshold=72_000, reason="ineffective"
    ),
]


def test_telegram_status_suppresses_auxiliary_and_retry_noise():
    """Auxiliary failures and retry backoff chatter should not hit Telegram."""
    noisy_messages = [
        "⚠ Auxiliary title generation failed: HTTP 400: Operation contains cybersecurity risk",
        "⚠ Compression summary failed: upstream error. Inserted a fallback context marker.",
        "🗜️ Compacting context — summarizing earlier conversation so I can continue...",
        "ℹ Configured compression model 'small-model' failed (timeout). Recovered using main model — check auxiliary.compression.model in config.yaml.",
        "⏳ Retrying in 4.2s (attempt 1/3)...",
        "⏱️ Rate limited. Waiting 30.0s (attempt 2/3)...",
        "⚠️ Max retries (3) exhausted — trying fallback...",
    ]

    for message in noisy_messages:
        assert _prepare_gateway_status_message(Platform.TELEGRAM, "warn", message) is None


def test_programmatic_surfaces_keep_raw_status():
    """Programmatic surfaces (local/api/webhook) must keep raw diagnostics.

    Negative case for the invariant: the chat-noise filter must not touch
    CLI/TUI diagnostics, API JSON, or webhook payloads.
    """
    message = "⏳ Retrying in 4.2s (attempt 1/3)..."

    for platform in ("local", "api_server", "webhook", "msgraph_webhook"):
        assert (
            _prepare_gateway_status_message(platform, "lifecycle", message) == message
        )


@pytest.mark.parametrize("message", ["still on it", "⏳ Working — 3 min"])
def test_telegram_status_keeps_legitimate_heartbeat_messages(message):
    """The compression filter must not swallow user-facing work heartbeats."""
    assert _prepare_gateway_status_message(Platform.TELEGRAM, "lifecycle", message) == message


@pytest.mark.parametrize("platform", CHAT_PLATFORMS)
@pytest.mark.parametrize("message", NOISY_STATUS_MESSAGES)
def test_all_chat_gateways_suppress_noise(platform, message):
    """Operational lifecycle/retry noise must be suppressed on every chat surface."""
    assert _prepare_gateway_status_message(platform, "warn", message) is None


@pytest.mark.parametrize("platform", CHAT_PLATFORMS)
@pytest.mark.parametrize(
    "message", ROUTINE_COMPRESSION_STATUS_SAMPLES, ids=lambda m: m[:32]
)
def test_all_routine_compression_statuses_suppressed_from_source_constants(
    platform, message
):
    """Every ROUTINE compression status the agent actually emits is filtered.

    Iterates the sample-formatted status strings built from the SAME
    constants the emission sites use (agent/conversation_compression.py's
    ROUTINE_COMPRESSION_STATUS_SAMPLES), so a reworded emit site that drifts
    past the noise regex fails here without anyone remembering to re-copy
    the literal into this file.
    """
    assert _prepare_gateway_status_message(platform, "lifecycle", message) is None


@pytest.mark.parametrize("platform", CHAT_PLATFORMS)
@pytest.mark.parametrize("message", VISIBLE_COMPRESSION_MESSAGES, ids=lambda m: m[:32])
def test_manual_compress_feedback_and_failure_notices_stay_visible(platform, message):
    """Manual /compress feedback and abort notices must never be swallowed.

    These are the deliberate carve-outs from routine-compression silence
    (#16775 failures, manual_compression_feedback.py) — widening the noise
    regex must not start eating them.
    """
    assert _prepare_gateway_status_message(platform, "warn", message) == message


@pytest.mark.parametrize("platform", ["slack", "matrix"])
def test_chat_gateways_redact_secret_in_provider_error(platform):
    """Provider-error bodies carrying secrets must never reach chat users.

    THE security invariant being widened from Telegram (#28533) to all chat
    surfaces (#39293): a leaked bearer token in a provider error body must be
    redacted/replaced before delivery on any chat platform.
    """
    raw = (
        "API call failed after 3 retries: HTTP 401 Unauthorized — "
        "Authorization: Bearer sk-ABCDEF0123456789abcdef0123"
    )

    sanitized = _sanitize_gateway_final_response(platform, raw)

    assert "sk-ABCDEF0123456789abcdef0123" not in sanitized
    assert "sk-ABCDEF" not in sanitized
    assert "HTTP 401" not in sanitized
    # The user gets the safe provider-error category instead of the raw body.
    assert "provider" in sanitized.lower()


@pytest.mark.parametrize("platform", ["slack", "matrix"])
def test_chat_gateways_redact_secret_in_non_error_body(platform):
    """Secrets must be redacted even when no provider-error rewrite fires.

    The provider-error case above is rewritten wholesale to a generic
    category string, so it cannot, on its own, prove the secret-redaction
    layer works — the rewrite would strip the body regardless. This case
    feeds ordinary assistant prose that merely *echoes* a bearer token (not
    a provider-error envelope), so `_redact_gateway_user_facing_secrets` is
    the only thing standing between the token and the user. Removing the
    redaction patterns makes this fail (genuine regression guard); the
    surrounding prose must survive intact.
    """
    raw = (
        "Sure — here is the example request you asked for: "
        "curl -H 'Authorization: Bearer sk-ABCDEF0123456789abcdef0123' "
        "https://api.example.com/v1/models"
    )

    sanitized = _sanitize_gateway_final_response(platform, raw)

    assert "sk-ABCDEF0123456789abcdef0123" not in sanitized
    assert "sk-ABCDEF" not in sanitized
    # The secret body is gone — assert the invariant, not the specific mask
    # marker. The outbound redactor delegates to redact_sensitive_text (#23810),
    # which masks as `***`/partial; the local pattern fallback uses `[REDACTED]`.
    assert "***" in sanitized or "[REDACTED]" in sanitized
    # Non-secret prose is preserved — redaction is surgical, not a wholesale
    # rewrite, on bodies that are not provider-error envelopes.
    assert "here is the example request you asked for" in sanitized


def test_plugin_platform_string_suppresses_noise():
    """Unknown/plugin chat platforms fail closed to the chat-filter path."""
    message = "⏳ Retrying in 4.2s (attempt 1/3)..."

    assert _prepare_gateway_status_message("irc", "warn", message) is None


@pytest.mark.parametrize("platform", CHAT_PLATFORMS)
def test_chat_gateways_keep_normal_answers(platform):
    """Normal assistant content must pass through unchanged on chat surfaces."""
    answer = "Here is the clean summary you asked for."

    assert _sanitize_gateway_final_response(platform, answer) == answer


@pytest.mark.parametrize("platform", CHAT_PLATFORMS)
def test_chat_gateways_drop_interrupt_sentinel(platform):
    """The interrupt-while-waiting sentinel is metadata, not a reply (#7921)."""
    sentinel = "Operation interrupted: waiting for model response (1.7s elapsed)."

    assert _sanitize_gateway_final_response(platform, sentinel) == ""
    assert _sanitize_gateway_final_response("local", sentinel) == sentinel


# Provider-failure statuses whose wording does not open with the generic
# envelope ("API failed", "HTTP 503", ...). Text copied from the emitting
# lines; a sample provider summary stands in where the line interpolates one.
PROVIDER_FAILURE_STATUSES_OUTSIDE_ENVELOPE = [
    # agent/conversation_loop.py, non-retryable client error (terminal).
    "❌ Provider safety filter blocked this request: HTTP 400: This request has "
    "been flagged for possible cybersecurity risk.",
    "❌ TLS certificate verification failed: [SSL: CERTIFICATE_VERIFY_FAILED] "
    "certificate verify failed: self-signed certificate in certificate chain",
    # Same, buffered while a fallback is pending.
    "⚠️ Provider safety filter blocked this request — trying fallback...",
    "⚠️ TLS certificate verification failed — trying fallback...",
    # Retries exhausted on billing (terminal).
    "❌ Provider reported usage/credit exhaustion (unverified — may be a "
    "content-filter rejection) — HTTP 400: You're out of extra usage.",
    "❌ Billing or credits exhausted — HTTP 402: You have no credits remaining. "
    "Please add credits to continue.",
    # Rate limit / billing / transport / auth failures handed to a fallback.
    "⚠️ Upstream DeepSeek rate-limited — switching to fallback model...",
    "⚠️ Provider reported usage/credit exhaustion (unverified — may be a "
    "content-filter rejection) — switching to fallback provider...",
    "⚠️ Billing or credits exhausted — switching to fallback provider...",
    "⚠️ Provider unreachable — switching to fallback provider...",
    "⚠️ Rate limited — switching to fallback provider...",
    "🔐 Authentication failed and could not be refreshed — switching to "
    "fallback provider...",
    "⏳ Nous Portal rate limit active — resets in 4m 12s.",
    "⏱️ Provider overloaded. Waiting 45.0s (attempt 1/3) (Z.AI Coding "
    "overload adaptive long backoff)...",
    # agent/chat_completion_helpers.py, provider stalls and stream retries.
    "⚠️ No response from provider for 180s (non-streaming, model: probe-model). "
    "Aborting call.",
    "⚠️ No response from provider for 180s (model: probe-model, context: "
    "~12,345 tokens). Reconnecting...",
    "⚠️ No first byte from provider in 60s (codex stream, model: probe-model). "
    "Reconnecting.",
    "⚠️ Codex stream sent no events for 90s after first byte (model: "
    "probe-model). Reconnecting.",
    "⚠️ No events from Bedrock for 120s (model: probe-model). Aborting...",
    "❌ Provider returned malformed streaming data after 3 attempts. The "
    "provider may be experiencing issues — try again in a moment.",
    "❌ Provider returned an empty response stream after 3 attempts. The "
    "provider may be experiencing issues — try again in a moment.",
    "❌ Connection to provider failed after 3 attempts. The provider may be "
    "experiencing issues — try again in a moment.",
    # Provider rejections that start payload compression or a fallback.
    "⚠️  Request payload too large (413) — compression attempt 1/3...",
    "Content filter terminated stream; switching to fallback...",
]

# Provider bodies that exceed the final-answer envelope heuristic
# (more than 4 newlines or more than 400 characters).
LONG_PROVIDER_FAILURE_STATUSES = [
    "❌ API failed after 2 retries — HTTP 500: Upstream request failed:\n"
    "  provider: probe-provider\n"
    "  model: probe-model\n"
    "  request_id: req_probe_123\n"
    "  detail: upstream worker crashed\n"
    "  hint: retry later",
    "❌ Non-retryable error (HTTP 502): " + ("Bad gateway from upstream worker. " * 14).strip(),
]

TELEGRAM_DROPPED_PROVIDER_STATUSES = [
    "❌ API failed after 3 retries — HTTP 400: request blocked because "
    "Operation contains cybersecurity risk. request_id=req_123",
    *PROVIDER_FAILURE_STATUSES_OUTSIDE_ENVELOPE,
    *LONG_PROVIDER_FAILURE_STATUSES,
]

# Statuses that are not provider failures stay a separate decision.
TELEGRAM_KEPT_NON_PROVIDER_STATUSES = [
    "❌ Model returned no content after all retries. No fallback providers configured.",
    "⚠️ The model declined to respond to this request (safety refusal).",
    "⚠️ Model declined to respond (safety refusal) — trying fallback...",
    "⚠️ Model fallback: probe-model via custom unavailable (rate limit); "
    "using backup-model via openrouter.",
    "↻ Switched to fallback: backup-model (openrouter)",
    "⚠️ Empty/malformed response — switching to fallback...",
]


@pytest.mark.parametrize("event_type", ["warn", "lifecycle"])
@pytest.mark.parametrize("raw", TELEGRAM_DROPPED_PROVIDER_STATUSES, ids=lambda m: m[:40])
def test_telegram_does_not_send_provider_status_errors(event_type, raw):
    """Provider errors stay in the local diagnostic stream during a turn."""
    assert _prepare_gateway_status_message(Platform.TELEGRAM, event_type, raw) is None
    assert _prepare_gateway_status_message(Platform.LOCAL, event_type, raw) == raw


@pytest.mark.parametrize("platform", [p for p in CHAT_PLATFORMS if p != "telegram"])
@pytest.mark.parametrize("raw", PROVIDER_FAILURE_STATUSES_OUTSIDE_ENVELOPE, ids=lambda m: m[:40])
def test_other_chat_gateways_keep_provider_failure_statuses(platform, raw):
    assert _prepare_gateway_status_message(platform, "lifecycle", raw) == raw


@pytest.mark.parametrize("platform", [p for p in CHAT_PLATFORMS if p != "telegram"])
@pytest.mark.parametrize("raw", LONG_PROVIDER_FAILURE_STATUSES, ids=lambda m: m[:40])
def test_other_chat_gateways_keep_long_provider_statuses_unchanged(platform, raw):
    assert _prepare_gateway_status_message(platform, "lifecycle", raw) == raw


@pytest.mark.parametrize("message", TELEGRAM_KEPT_NON_PROVIDER_STATUSES, ids=lambda m: m[:40])
def test_telegram_keeps_statuses_that_are_not_provider_failures(message):
    assert _prepare_gateway_status_message(Platform.TELEGRAM, "lifecycle", message) == message


def test_telegram_drops_the_real_safety_filter_status_and_keeps_the_answer():
    """Drive the agent's real non-retryable path with an HTTP 400 policy block."""
    from unittest.mock import MagicMock, patch

    import httpx
    import openai

    from run_agent import AIAgent

    body = {"error": {
        "message": "This request has been flagged for possible cybersecurity risk.",
        "type": "invalid_request_error",
        "code": "content_policy",
    }}
    response = httpx.Response(
        400, json=body, request=httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions"),
    )
    with (
        patch("run_agent.get_tool_definitions", return_value=[]),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="http://127.0.0.1:9/v1",
            provider="custom",
            model="probe-model",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    agent.client.chat.completions.create.side_effect = openai.BadRequestError(
        message=f"Error code: 400 - {body}", response=response, body=body,
    )
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    statuses = []
    agent.status_callback = lambda event_type, message: statuses.append((event_type, message))

    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("hello")

    assert any(
        message.startswith("❌ Provider safety filter blocked this request:")
        for _, message in statuses
    ), statuses
    assert [
        _prepare_gateway_status_message(Platform.TELEGRAM, event_type, message)
        for event_type, message in statuses
    ] == [None] * len(statuses)
    final = result.get("final_response") or ""
    assert "safety filter blocked this request" in final
    assert _sanitize_gateway_final_response(Platform.TELEGRAM, final)


def test_telegram_final_response_sanitizes_raw_provider_errors():
    """Final Telegram replies should not expose raw provider/security details."""
    raw = (
        "API call failed after 3 retries: HTTP 400: This request was blocked "
        "under the provider cybersecurity risk policy. request_id=req_abc"
    )

    sanitized = _sanitize_gateway_final_response(Platform.TELEGRAM, raw)

    assert "provider rejected" in sanitized.lower()
    assert "cybersecurity risk" not in sanitized.lower()
    assert "HTTP 400" not in sanitized
    assert "req_abc" not in sanitized


def test_telegram_final_response_redacts_auth_secrets():
    """Authentication errors should be useful without leaking key material."""
    raw = (
        "⚠️ Provider authentication failed: Incorrect API key provided: "
        "sk-live_abcdefghijklmnopqrstuvwxyz1234567890"
    )

    sanitized = _sanitize_gateway_final_response(Platform.TELEGRAM, raw)

    assert "authentication failed" in sanitized.lower()
    assert "check the configured credentials" in sanitized.lower()
    assert "sk-live" not in sanitized


def test_telegram_final_response_keeps_normal_answers():
    """Normal assistant content should not be rewritten."""
    answer = "Here is the clean summary you asked for."

    assert _sanitize_gateway_final_response(Platform.TELEGRAM, answer) == answer


# Synthetic credential shapes from #23810. Bodies are placeholder gibberish —
# never real tokens — but they match the canonical redaction patterns. The
# outbound gateway redactor previously used a narrow local pattern subset that
# leaked the GitHub fine-grained PAT and Telegram bot-token shapes; it now
# delegates to agent.redact.redact_sensitive_text, the authoritative redactor
# already used for logs/tool-output/approval prompts.
_ISSUE_23810_SECRET_SHAPES = {
    "openai_sk": "sk-" + "a1b2c3d4e5f6a7b8c9d0",
    "github_fine_grained_pat": "github_pat_" + "1A" * 41,
    "github_classic_pat": "ghp_" + "Ab3Cd4Ef5Gh6Ij7Kl8Mn9Op0Qr1St2Uv3Wx",
    "telegram_bot_token": "bot1234567890:" + "AAH" * 13 + "x",
    "openrouter_v1": "sk-or-v1-" + "Z9" * 36 + "q",
}


@pytest.mark.parametrize("platform", CHAT_PLATFORMS)
@pytest.mark.parametrize("shape_name", sorted(_ISSUE_23810_SECRET_SHAPES))
def test_chat_gateways_redact_all_issue_23810_credential_shapes(platform, shape_name):
    """Outbound chat must mask every credential shape the banner promises.

    Regression guard for #23810: the gateway claimed "chat responses are
    scrubbed before delivery", but the outbound redactor used a divergent
    narrow pattern set that leaked the GitHub fine-grained PAT and Telegram
    bot-token shapes verbatim. Feed each shape as ordinary assistant prose
    (not a provider-error envelope, so no wholesale rewrite fires) and assert
    the secret body never reaches the user while surrounding prose survives.
    """
    secret = _ISSUE_23810_SECRET_SHAPES[shape_name]
    raw = f"Sure, here is the token you asked me to echo: {secret} — done."

    sanitized = _sanitize_gateway_final_response(platform, raw)

    assert secret not in sanitized, f"{shape_name} leaked verbatim on {platform}"
    # Prose around the secret is preserved — redaction is surgical.
    assert "here is the token you asked me to echo" in sanitized
    assert sanitized.endswith("done.")


@pytest.mark.asyncio
async def test_storage_startup_diagnostic_does_not_resolve_telegram_transport(monkeypatch, caplog):
    import sqlite3
    from types import SimpleNamespace
    from unittest.mock import Mock

    import gateway.run as gateway_run

    transport = Mock()
    monkeypatch.setattr(gateway_run, "resolve_delivery_transport", transport)
    runner = SimpleNamespace(
        _session_db_init_error=sqlite3.OperationalError("database is locked"),
        config=SimpleNamespace(platforms={
            Platform.TELEGRAM: SimpleNamespace(home_channel=SimpleNamespace(chat_id="-1001")),
        }),
        adapters={},
    )

    await gateway_run.GatewayRunner._send_session_db_warning_notifications(runner)

    transport.assert_not_called()
    assert "database is locked" in caplog.text
