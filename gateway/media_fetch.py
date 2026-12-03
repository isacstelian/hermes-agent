"""Deliver ``MEDIA:<path>`` files that live inside a remote terminal sandbox (#466).

``validate_media_delivery_path`` only accepts files on the gateway host. When the terminal backend
is ssh / daytona / vercel (any backend that reports its ``_remote_home``), the agent's artifact is
on another filesystem, so the tag was silently dropped. This module pulls the file through the
active environment's ``fetch_file`` into the document cache (already an allowlisted delivery root)
and hands back the host copy. Backends without a known remote home (docker outside its mounts,
modal, plugin sandboxes) still get the conservative any-component denylist, so a ``/root/...`` artifact
there is not fetched — set ``_remote_home`` on the environment to opt in.

The remote path is screened against the same denylist as local deliveries BEFORE any bytes move,
and again after ``readlink -f`` (fail closed when it cannot resolve) — a remote fetch must never
become a bypass of the host denylist. Strict mode (``HERMES_MEDIA_DELIVERY_STRICT``) keeps its
pre-existing behaviour: nothing is fetched, since a fetched copy would land in an allowlisted root
and skip the recency gate strict mode exists for.
"""

from __future__ import annotations

import logging
import os
import posixpath
import re
import uuid
from pathlib import Path, PurePosixPath
from typing import Optional, Tuple, Callable

from agent.file_safety import is_project_env_basename
from gateway.platforms.base import (
    _MEDIA_DELIVERY_DENIED_HOME_SUBPATHS, _MEDIA_DELIVERY_DENIED_PREFIXES, _ROOT_CREDENTIAL_PATHS)

logger = logging.getLogger(__name__)

# Telegram bot uploads cap at 50 MB; the other platforms are in the same range. Independent of
# tools.image_source._MAX_HOST_READ_BYTES (250 MiB, local reads): do not sync the two.
_FETCH_MAX_BYTES = 50 * 1024 * 1024

_DENIED_PREFIXES = tuple(PurePosixPath(p) for p in _MEDIA_DELIVERY_DENIED_PREFIXES)
# Credential dirs under the sandbox home plus the Hermes stores, which live at ``~/.hermes`` there.
_DENIED_HOME_RELATIVE = tuple(PurePosixPath(s) for s in _MEDIA_DELIVERY_DENIED_HOME_SUBPATHS) + tuple(
    PurePosixPath(".hermes", *PurePosixPath(rel.replace(os.sep, "/")).parts) for rel in _ROOT_CREDENTIAL_PATHS)


def remote_path_is_denied(path: str, remote_home: Optional[str] = None) -> bool:
    """Pure string check (the remote fs can't be stat'd from here) applying the host denylist to a
    sandbox path. Unknown home ⇒ home-relative entries match ANY path component (conservative)."""
    target = PurePosixPath(posixpath.normpath(path))
    if not target.is_absolute():
        return True
    home = PurePosixPath(posixpath.normpath(remote_home)) if remote_home else None

    def _under(root: PurePosixPath) -> bool:
        return target == root or root in target.parents

    # The sandbox's own home may be a denied system prefix (/root); its credential subpaths are
    # separate, more specific entries — same exception as _path_under_denied_prefix.
    if any(_under(p) for p in _DENIED_PREFIXES if p != home):
        return True
    if home is not None:
        return any(_under(home / rel) for rel in _DENIED_HOME_RELATIVE)
    parts = target.parts
    return any(parts[i:i + len(rel.parts)] == rel.parts
               for rel in _DENIED_HOME_RELATIVE for i in range(len(parts) - len(rel.parts) + 1))


def _active_remote_env():
    """The live remote BaseEnvironment for the current session, or None (local backend / no env yet).
    Keyed by the session id the turn registered its sandbox under (falls back to the session key)."""
    from agent.prompt_builder import _REMOTE_TERMINAL_BACKENDS, _plugin_backend_is_remote
    from gateway.platforms.base import _tenv
    from gateway.session_context import get_session_env
    from terminal_backends.lifecycle import get_active_env
    backend = _tenv("TERMINAL_ENV", "local").strip().lower()
    if backend not in _REMOTE_TERMINAL_BACKENDS and not _plugin_backend_is_remote(backend):
        return None
    return get_active_env(get_session_env("HERMES_SESSION_ID") or get_session_env("HERMES_SESSION_KEY") or "default")


MEDIA_FETCH_MAX_BYTES_ENV = "HERMES_MEDIA_FETCH_MAX_BYTES"
_MEDIA_FETCH_MAX_BYTES_DEFAULT = 50 * 1024 * 1024

def media_fetch_max_bytes() -> int:
    """Return the configured remote-fetch size cap in bytes."""
    raw = os.environ.get(MEDIA_FETCH_MAX_BYTES_ENV, "").strip()
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return _MEDIA_FETCH_MAX_BYTES_DEFAULT


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} bytes"


def _sanitize_basename(path: str) -> str:
    name = posixpath.basename(posixpath.normpath(path.replace("\\", "/")))
    name = "".join(c for c in name if c.isprintable() and c not in '/\\:*?"<>|')
    return name.strip() or "file"


def acquire_media_delivery_lease(
    task_id: Optional[str] = None,
    task_id_factory: Optional[Callable[[], Optional[str]]] = None,
):
    """Keep a remote task environment alive through attachment delivery.

    The lease is acquired before the terminal environment necessarily exists;
    this closes the turn-finalizer race with lazy sandbox creation. Callers
    must release the returned object after media paths have been pulled into
    the host cache. Local turns need no lease and return ``None``.
    """
    backend = _backend_name()
    from agent.prompt_builder import _REMOTE_TERMINAL_BACKENDS, _plugin_backend_is_remote

    if backend not in _REMOTE_TERMINAL_BACKENDS and not _plugin_backend_is_remote(backend):
        return None
    if not task_id and task_id_factory is not None:
        task_id = task_id_factory()
    if not task_id:
        return None
    from terminal_backends.lifecycle import acquire_environment_lease

    return acquire_environment_lease(task_id)


def stage_inbound_media(
    paths: list[str], task_id: Optional[str]
) -> list[tuple[str, str]]:
    """Push host-cached inbound files into a remote Docker container.

    Returns ``(basename, reason)`` entries for files that could not be staged.
    Local Docker uses bind mounts and therefore needs no transfer.
    """
    backend = _backend_name()
    if backend != "docker" or not task_id or not paths:
        return []

    from terminal_backends.credential_files import (
        from_agent_visible_cache_path,
        get_cache_directory_mounts,
        to_agent_visible_cache_path,
    )
    from terminal_backends.artifacts.bridge import ArtifactBridge
    from terminal_backends.lifecycle import ensure_task_env

    try:
        env = ensure_task_env(task_id)
    except Exception as exc:  # noqa: BLE001 — convert startup failure to a note
        logger.warning("Remote Docker environment creation failed: %s", exc)
        env = None
    if env is None:
        return [
            (Path(from_agent_visible_cache_path(str(path))).name or "file",
             "remote Docker environment unavailable")
            for path in paths
        ]
    if not bool(getattr(env, "remote_endpoint", False)):
        return []

    mounts = get_cache_directory_mounts()
    failures: list[tuple[str, str]] = []
    for raw_path in paths:
        host_path = Path(from_agent_visible_cache_path(str(raw_path)))
        container_path = to_agent_visible_cache_path(str(host_path))
        mount = next(
            (
                entry
                for entry in mounts
                if container_path == entry["container_path"]
                or container_path.startswith(entry["container_path"] + "/")
            ),
            None,
        )
        if mount is None or container_path == str(host_path):
            failures.append((host_path.name or "file", "not in a managed media cache"))
            continue
        try:
            bridge = ArtifactBridge(
                env,
                cache_dir=mount["host_path"],
                host_roots=(mount["host_path"],),
                container_roots=(mount["container_path"],),
            )
            bridge.push(host_path, container_path)
        except Exception as exc:  # noqa: BLE001 — report all staging failures
            logger.warning("Inbound media staging failed for %s: %s", host_path.name, exc)
            failures.append((host_path.name or "file", str(exc)))
    return failures


def _active_remote_environment(task_id: Optional[str] = None):
    """Return ``(backend_name, env)`` when a remote terminal backend is active.

    ``backend`` is ``""`` when the configured backend is local (nothing to
    fetch from). ``env`` is None when the backend is remote but no live
    session exists — with an ephemeral sandbox the artifact is gone with it,
    so this is a real "cannot deliver", not something to retry.

    The gateway keys terminal environments by session id. ``get_active_env``
    already collapses that id onto ``"default"`` in shared-container mode;
    an explicit session miss must not fall back to another session's sandbox.
    """
    backend = _backend_name()
    from agent.prompt_builder import _REMOTE_TERMINAL_BACKENDS, _plugin_backend_is_remote

    if backend not in _REMOTE_TERMINAL_BACKENDS and not _plugin_backend_is_remote(backend):
        return "", None
    try:
        from terminal_backends.lifecycle import get_active_env

        return backend, get_active_env(task_id or "default")
    except Exception as exc:
        logger.debug("Remote media fetch: could not resolve active env: %s", exc)
        return backend, None


def fetch_remote_media_with_reason(
    path: str,
    task_id: Optional[str] = None,
    max_bytes: Optional[int] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Fetch *path* from the active remote backend into the document cache.

    Returns ``(local_path, None)`` on success, where *local_path* has already
    passed ``validate_media_delivery_path``, or ``(None, reason)`` with a
    short reason for the log. Never raises: a bug here must not break the
    delivery of the message itself.
    """
    from gateway.platforms.base import (
        get_document_cache_dir,
        validate_media_delivery_path,
    )
    from terminal_backends.artifacts.bridge import ArtifactBridge, ArtifactTransferError

    from gateway.media_policy import media_delivery_strict
    if media_delivery_strict():
        return None, "denied by the strict delivery policy"
    backend, env = _active_remote_environment(task_id)
    if not backend:
        return None, "no remote terminal backend is active"
    if env is None:
        return None, f"no active {backend} terminal session to fetch from"

    candidate = posixpath.normpath(str(path).strip())
    remote_home = getattr(env, "remote_home", getattr(env, "_remote_home", None))
    if candidate == "~" or candidate.startswith("~/"):
        if not remote_home:
            return None, "cannot resolve ~ in the backend"
        candidate = posixpath.normpath(posixpath.join(remote_home, candidate[2:]))
    if not candidate.startswith("/"):
        return None, "only absolute paths can be fetched from the backend"

    if remote_path_is_denied(candidate, remote_home):
        return None, "the path is not allowed for delivery"

    try:
        # Best-effort symlink resolution so a link planted at an innocuous
        # path cannot smuggle out a denied credential file.
        resolved = env.fetch_realpath(candidate)
        if (resolved is None or remote_path_is_denied(resolved, remote_home)
                or is_project_env_basename(posixpath.basename(resolved))):
            return None, "the path is not allowed for delivery"

        size = env.fetch_file_size(resolved or candidate)
        if size is None:
            return None, (
                "the file is not in the agent sandbox (it was never created, "
                "or it was written to a different path)"
            )
        limit = max_bytes or media_fetch_max_bytes()
        if size > limit:
            return None, (
                f"the file is {_format_size(size)}, above the "
                f"{_format_size(limit)} delivery limit"
            )

        cache_dir = get_document_cache_dir()
        dest = cache_dir / (
            f"doc_{uuid.uuid4().hex[:12]}_{_sanitize_basename(candidate)}"
        )
        remote_source = resolved or candidate
        bridge = ArtifactBridge(
            env,
            cache_dir=cache_dir,
            host_roots=(cache_dir,),
            container_roots=(posixpath.dirname(remote_source) or "/",),
        )
        bridge.pull(remote_source, destination=dest, max_bytes=limit)
    except ArtifactTransferError as exc:
        return None, str(exc)
    except Exception as exc:
        logger.warning(
            "Remote media fetch failed for %s backend: %s", backend, exc,
            exc_info=True,
        )
        return None, f"fetching from the {backend} backend failed"

    validated = validate_media_delivery_path(str(dest))
    if not validated:
        try:
            Path(dest).unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not clean rejected media copy: %s", exc)
        return None, "the fetched file failed delivery validation"

    logger.info(
        "Fetched remote media from %s backend: %s (%s)",
        backend, "<artifact>", _format_size(size),
    )
    return validated, None


def _backend_name():
    from terminal_backends.config import _tenv
    return _tenv("TERMINAL_ENV", "local").strip().lower()


def fetch_remote_media(path: str) -> Optional[str]:
    """Host path of a validated copy of sandbox file ``path``, or None (never raises). Only fires
    when a remote backend is active; the caller has already failed local validation."""
    from gateway.media_policy import media_delivery_strict
    if media_delivery_strict():
        return None
    env = _active_remote_env()
    if env is None:
        return None
    from gateway.platforms.base import DOCUMENT_CACHE_DIR, _normalize_media_tag_path, validate_media_delivery_path
    from gateway.platforms.base_log_safety import _log_safe_path
    from terminal_backends.environment import FileFetchError

    remote_home = getattr(env, "_remote_home", None)
    candidate = posixpath.normpath(_normalize_media_tag_path(str(path)) or "")
    if candidate == "~" or candidate.startswith("~/"):
        if not remote_home:
            return None
        candidate = posixpath.normpath(posixpath.join(remote_home, candidate[2:]))
    if not candidate.startswith("/") or remote_path_is_denied(candidate, remote_home):
        return None
    try:
        # ``[ -f ]`` in fetch_file follows symlinks, so the link TARGET is what gets screened;
        # an unresolvable path fails closed rather than trusting the unresolved name.
        resolved = env.fetch_realpath(candidate)
        # The copy is renamed below, so the validator's basename rule can't see a sandbox .env.
        if (resolved is None or remote_path_is_denied(resolved, remote_home)
                or is_project_env_basename(posixpath.basename(resolved))):
            return None
        basename = re.sub(r"[^\w.\-]", "_", posixpath.basename(resolved)) or "file"
        dest = Path(DOCUMENT_CACHE_DIR) / f"remote_{uuid.uuid4().hex[:12]}_{basename}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        env.fetch_file(resolved, dest, max_bytes=_FETCH_MAX_BYTES)
    except FileFetchError as exc:
        logger.warning("Remote media fetch of %s skipped: %s", _log_safe_path(candidate), exc)
        return None
    except Exception:
        logger.warning("Remote media fetch of %s failed", _log_safe_path(candidate), exc_info=True)
        return None
    validated = validate_media_delivery_path(str(dest))
    if not validated:
        dest.unlink(missing_ok=True)
        return None
    logger.info("Fetched remote media %s from the %s sandbox", _log_safe_path(candidate), type(env).__name__)
    return validated
