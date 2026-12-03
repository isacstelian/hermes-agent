"""Effective daemon endpoint and profile-scoped input staging for remote Docker."""
import hashlib
import json
import logging
import os
import posixpath
import re
import shlex
import subprocess
import tempfile
from pathlib import Path
from hermes_constants import get_hermes_home
from terminal_backends.artifacts.bridge import ArtifactBridge, ArtifactTransferError
from terminal_backends.credential_files import get_credential_file_mounts, get_skills_directory_mount
logger = logging.getLogger(__name__)
_podman_cli_cache = {}
_REMOTE_CREDENTIAL_MANIFEST = "/root/.hermes/.hermes-managed-credentials.json"

def _docker_endpoint_value_is_remote(endpoint: str) -> bool:
    endpoint = (endpoint or "").strip().lower()
    if endpoint.startswith(("unix://", "npipe://")):
        return False
    return bool(endpoint)


def _docker_cli_is_podman(docker_exe: str) -> bool:
    """Detect Podman even when installed as a ``docker`` compatibility shim."""
    resolved = os.path.realpath(docker_exe)
    if os.path.basename(resolved).lower().startswith("podman"):
        return True
    if not os.path.isfile(docker_exe):
        return False
    cached = _podman_cli_cache.get(resolved)
    if cached is not None:
        return cached
    try:
        version = subprocess.run(
            [docker_exe, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            stdin=subprocess.DEVNULL,
        )
        is_podman = "podman" in (
            (version.stdout or "") + "\n" + (version.stderr or "")
        ).lower()
    except (OSError, subprocess.TimeoutExpired):
        is_podman = False
    _podman_cli_cache[resolved] = is_podman
    return is_podman


def docker_endpoint_is_remote(docker_exe: str) -> bool:
    """Classify the effective Docker daemon endpoint.

    Bind sources are resolved on the daemon host, so an SSH/TCP daemon must
    never receive Hermes' local cache/credential auto-mounts. An explicit
    ``DOCKER_CONTEXT`` wins over ``DOCKER_HOST``, matching Docker CLI
    precedence. Unknown named contexts fail closed as remote.
    """
    runtime_name = os.path.basename(os.path.realpath(docker_exe)).lower()
    if _docker_cli_is_podman(docker_exe):
        # Podman has no ``docker context`` command. Its documented remote
        # selectors enable remote mode explicitly; without either selector
        # the Linux CLI talks to its local runtime.
        container_host = (os.getenv("CONTAINER_HOST") or "").strip()
        if container_host:
            return _docker_endpoint_value_is_remote(container_host)
        return runtime_name.startswith("podman-remote") or bool(
            (os.getenv("CONTAINER_CONNECTION") or "").strip()
        )

    context = (os.getenv("DOCKER_CONTEXT") or "").strip()
    explicit_host = (os.getenv("DOCKER_HOST") or "").strip()
    if not context and explicit_host:
        return _docker_endpoint_value_is_remote(explicit_host)
    if not context:
        try:
            shown = subprocess.run(
                [docker_exe, "context", "show"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                stdin=subprocess.DEVNULL,
            )
            if shown.returncode != 0:
                return True
            context = shown.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return True
    if not context or context == "default":
        return False

    try:
        inspected = subprocess.run(
            [
                docker_exe,
                "context",
                "inspect",
                context,
                "--format",
                "{{.Endpoints.docker.Host}}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return True
    if inspected.returncode != 0:
        return True
    endpoint = inspected.stdout.strip()
    return True if not endpoint else _docker_endpoint_value_is_remote(endpoint)


def _volume_spec_uses_host_path(spec: str) -> bool:
    """Return True when a Docker ``source:target`` spec is a bind mount."""
    source = spec.split(":", 1)[0]
    return (
        source.startswith(("/", ".", "~", "\\"))
        or "/" in source
        or "\\" in source
        or bool(re.match(r"^[A-Za-z]:[\\/]", spec))
    )


def _extra_args_use_host_bind(extra_args: list[str]) -> bool:
    """Detect bind mounts passed outside the structured volumes setting."""
    for index, arg in enumerate(extra_args):
        if arg in ("-v", "--volume"):
            if index + 1 >= len(extra_args) or _volume_spec_uses_host_path(
                extra_args[index + 1]
            ):
                return True
        if arg.startswith(("-v=", "--volume=")) and _volume_spec_uses_host_path(
            arg.split("=", 1)[1]
        ):
            return True
        if arg == "--mount" and index + 1 < len(extra_args):
            if "type=bind" in extra_args[index + 1].lower():
                return True
        if arg.startswith("--mount=") and "type=bind" in arg.lower():
            return True
    return False


def stage_remote_auto_inputs(self) -> None:
    """Mirror declared credentials and skills when bind mounts are invalid."""
    if not getattr(self, "_remote_endpoint", False):
        return

    bridge_cache = get_hermes_home() / "cache" / "artifact-bridge"
    entries = {}
    for entry in get_credential_file_mounts():
        container_path = posixpath.normpath(entry["container_path"])
        if not container_path.startswith("/root/.hermes/") or (
            container_path == _REMOTE_CREDENTIAL_MANIFEST
        ):
            raise RuntimeError(
                "Docker remote credential path must stay under /root/.hermes: "
                f"{entry['container_path']}"
            )
        source = Path(entry["host_path"])
        if source.is_file():
            entries[container_path] = source

    if getattr(self, "_persistent", False):
        previous_paths: set[str] = set()
        metadata = self.fetch_file_metadata(_REMOTE_CREDENTIAL_MANIFEST)
        if metadata is not None:
            if metadata[0] > 64 * 1024:
                raise RuntimeError(
                    "Docker remote credential manifest exceeds 64 KiB"
                )
            with tempfile.TemporaryDirectory() as temp_dir:
                local_manifest = Path(temp_dir) / "credentials.json"
                self.fetch_file(
                    _REMOTE_CREDENTIAL_MANIFEST,
                    str(local_manifest),
                    max_bytes=64 * 1024,
                )
                try:
                    manifest = json.loads(local_manifest.read_text(encoding="utf-8-sig"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RuntimeError(
                        "Docker remote credential manifest is unreadable"
                    ) from exc
            if not isinstance(manifest, list) or any(
                not isinstance(path, str)
                or posixpath.normpath(path) != path
                or not path.startswith("/root/.hermes/")
                or path == _REMOTE_CREDENTIAL_MANIFEST
                for path in manifest
            ):
                raise RuntimeError(
                    "Docker remote credential manifest contains an unsafe path"
                )
            previous_paths = set(manifest)

        stale_paths = sorted(previous_paths - entries.keys())
        if stale_paths:
            remove_result = self.execute(
                "rm -f -- "
                + " ".join(shlex.quote(path) for path in stale_paths),
                timeout=30,
            )
            if remove_result.get("returncode", 1) != 0:
                raise RuntimeError(
                    "Docker remote credential revocation failed: "
                    + remove_result.get("output", "").strip()
                )

    for container_path, host_path in entries.items():
        try:
            ArtifactBridge(
                self,
                cache_dir=bridge_cache,
                host_roots=(host_path.parent,),
                container_roots=(posixpath.dirname(container_path) or "/",),
            ).push(host_path, container_path)
        except (ArtifactTransferError, OSError, ValueError) as exc:
            raise RuntimeError(
                f"Docker remote input staging failed for {container_path}: {exc}"
            ) from exc

    if getattr(self, "_persistent", False):
        bridge_cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=bridge_cache) as temp_dir:
            local_manifest = Path(temp_dir) / "credentials.json"
            local_manifest.write_text(json.dumps(sorted(entries)), encoding="utf-8")
            try:
                ArtifactBridge(
                    self,
                    cache_dir=bridge_cache,
                    host_roots=(local_manifest.parent,),
                    container_roots=(
                        posixpath.dirname(_REMOTE_CREDENTIAL_MANIFEST),
                    ),
                ).push(local_manifest, _REMOTE_CREDENTIAL_MANIFEST)
            except (ArtifactTransferError, OSError, ValueError) as exc:
                raise RuntimeError(
                    "Docker remote credential manifest staging failed: "
                    f"{exc}"
                ) from exc

    for entry in get_skills_directory_mount():
        source = Path(entry["host_path"])
        container_path = entry["container_path"]
        if not source.is_dir():
            continue
        try:
            ArtifactBridge(
                self,
                cache_dir=bridge_cache,
                host_roots=(source,),
                container_roots=(
                    posixpath.dirname(container_path) or "/",
                ),
            ).push_tree(source, container_path)
        except (ArtifactTransferError, OSError, ValueError) as exc:
            raise RuntimeError(
                f"Docker remote input staging failed for {container_path}: {exc}"
            ) from exc


