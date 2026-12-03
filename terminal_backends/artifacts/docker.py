"""Streaming, verified Docker artifact transports; lifecycle stays with the owner."""
import hashlib
import logging
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Iterable, Optional
from terminal_backends.environment import BaseEnvironment, FileFetchError, _FETCH_TIMEOUT_SECONDS
logger = logging.getLogger(__name__)

class DockerArtifacts:
    def __init__(self, environment):
        self.environment = environment

    def _host_path_for(self, container_path: str) -> Optional[str]:
        """Map a container path onto its persistent bind-mount host path.

        Only covers the sandbox-managed /root and /workspace mounts; paths
        outside them (tmpfs, explicit docker_volumes) return None and go
        through ``docker cp`` instead. The path is normalized first so
        ``/root/../etc/passwd`` can't escape the mapped root.

        Note this is a HOST-side view, which only exists when the Docker
        daemon runs on the same machine as Hermes. With a remote daemon
        (``DOCKER_HOST=ssh://...``) the bind mounts materialize on the daemon
        host, so ``os.path.isfile`` below fails and the caller falls through
        to ``docker cp`` — which streams over the daemon connection and works
        either way.
        """
        normalized = posixpath.normpath(container_path)
        for prefix, host_root in (("/root", self.environment._home_dir),
                                  ("/workspace", self.environment._workspace_dir)):
            if not host_root:
                continue
            if normalized == prefix or normalized.startswith(prefix + "/"):
                return os.path.join(host_root, normalized[len(prefix):].lstrip("/"))
        return None

    def fetch_file_metadata_many(
        self, remote_paths: Iterable[str]
    ) -> dict[str, tuple[int, str] | None]:
        """Hash many container files through one Docker exec round trip."""
        paths = list(dict.fromkeys(remote_paths))
        if not paths:
            return {}
        if any(
            not isinstance(path, str)
            or not path.startswith("/")
            or any(ord(char) < 32 for char in path)
            for path in paths
        ):
            raise FileFetchError("invalid path in container metadata batch")
        marker = f"__HERMES_META_{uuid.uuid4().hex[:12]}__"
        command = (
            "manifest=$(mktemp) && indexes=$(mktemp) && sizes=$(mktemp) && "
            "digests=$(mktemp) || exit 1\n"
            "trap 'rm -f -- \"$manifest\" \"$indexes\" \"$sizes\" "
            "\"$digests\"' EXIT\n"
            "index=0\n"
            "while IFS= read -r path; do\n"
            "  if test -f \"$path\"; then\n"
            "    printf '%s\\0' \"$path\" >> \"$manifest\" || exit 1\n"
            "    printf '%s\\n' \"$index\" >> \"$indexes\" || exit 1\n"
            "  else\n"
            f"    printf '{marker}%s MISSING\\n' \"$index\"\n"
            "  fi\n"
            "  index=$((index + 1))\n"
            "done\n"
            "if test -s \"$manifest\"; then\n"
            "  xargs -0 stat -c '%s' -- < \"$manifest\" > \"$sizes\" || exit 1\n"
            "  if command -v sha256sum >/dev/null 2>&1; then\n"
            "    xargs -0 sha256sum -- < \"$manifest\" | "
            "awk '{print $1}' > \"$digests\"\n"
            "  elif command -v shasum >/dev/null 2>&1; then\n"
            "    xargs -0 shasum -a 256 -- < \"$manifest\" | "
            "awk '{print $1}' > \"$digests\"\n"
            "  elif command -v openssl >/dev/null 2>&1; then\n"
            "    xargs -0 openssl dgst -sha256 -- < \"$manifest\" | "
            "awk '{print $NF}' > \"$digests\"\n"
            "  else exit 127; fi\n"
            "  test \"${PIPESTATUS[0]}\" -eq 0 || exit 1\n"
            f"  paste \"$indexes\" \"$sizes\" \"$digests\" | "
            f"while IFS='\t' read -r item_index size digest; do "
            f"printf '{marker}%s %s %s\\n' \"$item_index\" \"$size\" "
            "\"$digest\"; done\n"
            "fi"
        )
        result = self.environment.execute(
            command,
            stdin_data="\n".join(paths) + "\n",
            timeout=_FETCH_TIMEOUT_SECONDS,
            rewrite_compound_background=False,
        )
        if int(result.get("returncode") or 0) != 0:
            raise FileFetchError("container metadata batch failed")
        metadata: dict[str, tuple[int, str] | None] = {
            path: None for path in paths
        }
        pattern = re.compile(
            rf"^{re.escape(marker)}([0-9]+) ([0-9]+) ([0-9a-fA-F]{{64}})$"
        )
        missing = re.compile(rf"^{re.escape(marker)}([0-9]+) MISSING$")
        for line in (result.get("output") or "").splitlines():
            match = pattern.fullmatch(line.strip())
            if match:
                index = int(match.group(1))
                if index < len(paths):
                    metadata[paths[index]] = (
                        int(match.group(2)), match.group(3).lower()
                    )
                continue
            match = missing.fullmatch(line.strip())
            if match and int(match.group(1)) >= len(paths):
                raise FileFetchError("invalid container metadata batch response")
        return metadata

    def fetch_file(
        self,
        remote_path: str,
        local_dest: str,
        max_bytes: int | None = None,
    ) -> None:
        """Copy a file out of the container to *local_dest* on the host.

        Persistent /root and /workspace are bind mounts, so those paths copy
        straight from the host-side view when it exists. Everything else
        streams through ``docker cp`` (the Archive API). ``-L`` dereferences
        symlinks inside the container so the copy can never land as a
        host-side symlink. If the archive API cannot see a tmpfs/userspace
        mount, a raw ``docker exec tar`` stream is used before the capped
        base64 compatibility fallback.
        """
        host_path = self.environment._host_path_for(remote_path)
        if host_path and os.path.isfile(host_path):
            with open(host_path, "rb") as source, open(local_dest, "wb") as destination:
                remaining = None if max_bytes is None else max_bytes + 1
                while remaining is None or remaining > 0:
                    amount = (
                        1024 * 1024
                        if remaining is None
                        else min(1024 * 1024, remaining)
                    )
                    chunk = source.read(amount)
                    if not chunk:
                        break
                    destination.write(chunk)
                    if remaining is not None:
                        remaining -= len(chunk)
            if max_bytes is not None and os.path.getsize(local_dest) > max_bytes:
                self.environment._remove_local_transfer_target(local_dest)
                raise FileFetchError(
                    f"{remote_path!r} exceeds the {max_bytes}-byte transfer limit"
                )
            return

        if not self.environment._container_id:
            raise FileFetchError("Docker container not started")
        result = None
        cp_error: FileFetchError | None = None
        if max_bytes is not None:
            try:
                self.environment._fetch_file_with_cp_archive(
                    remote_path, local_dest, max_bytes=max_bytes
                )
                return
            except FileFetchError as exc:
                cp_error = exc
        else:
            try:
                result = subprocess.run(
                    [self.environment._docker_exe, "cp", "-L",
                     f"{self.environment._container_id}:{remote_path}", local_dest],
                    capture_output=True,
                    text=True,
                    timeout=_FETCH_TIMEOUT_SECONDS,
                    stdin=subprocess.DEVNULL,
                )
            except subprocess.TimeoutExpired:
                result = None
        if cp_error is not None or result is None or result.returncode != 0:
            # The archive API reads the container's ROOTFS LAYERS, not the
            # mounts stacked on top of them: a file on a tmpfs (/root and
            # /workspace are tmpfs whenever container_persistent is false) is
            # reported as "Could not find the file" even though the container
            # sees it, and a userspace runtime like gVisor widens the gap.
            # The exec channel reads the container's real view, so fall back
            # to raw tar instead of declaring the file missing.
            if cp_error is not None:
                detail = str(cp_error)
            else:
                detail = "timed out" if result is None else result.stderr.strip()
            logger.info(
                "docker cp of %r failed (%s) — falling back to raw exec-tar",
                remote_path, detail,
            )
            self.environment._remove_local_transfer_target(local_dest)
            try:
                if max_bytes is None:
                    self.environment._fetch_file_with_tar(remote_path, local_dest)
                else:
                    self.environment._fetch_file_with_tar(
                        remote_path, local_dest, max_bytes=max_bytes
                    )
                return
            except FileFetchError as tar_error:
                size = self.environment.fetch_file_size(remote_path)
                fallback_limit = self.environment._base64_transfer_limit_bytes
                if max_bytes is not None:
                    fallback_limit = min(fallback_limit, max_bytes)
                if size is None or size > fallback_limit:
                    raise tar_error
                logger.info(
                    "exec-tar pull of %r failed — using capped base64 fallback",
                    remote_path,
                )
                BaseEnvironment.fetch_file(self.environment, 
                    remote_path, local_dest, max_bytes=fallback_limit
                )
                return
        if not os.path.isfile(local_dest):
            # docker cp of a directory materializes a directory — reject it.
            shutil.rmtree(local_dest, ignore_errors=True)
            raise FileFetchError(f"{remote_path!r} is not a regular file")

    @staticmethod
    def _remove_local_transfer_target(path: str) -> None:
        target = Path(path)
        try:
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not clean local transfer target: %s", exc)

    def _fetch_file_with_cp_archive(
        self,
        container_path: str,
        local_dest: str,
        *,
        max_bytes: int,
    ) -> None:
        """Pull one bounded file through Docker's Archive API."""
        if not self.environment._container_id:
            raise FileFetchError("Docker container not started")
        normalized = posixpath.normpath(container_path)
        if not normalized.startswith("/") or normalized == "/":
            raise FileFetchError(
                f"invalid container artifact path: {container_path!r}"
            )
        self.environment._fetch_file_from_archive_command(
            [
                self.environment._docker_exe,
                "cp",
                "-L",
                f"{self.environment._container_id}:{normalized}",
                "-",
            ],
            container_path,
            local_dest,
            max_bytes=max_bytes,
            transport="docker cp",
        )

    def _fetch_file_from_archive_command(
        self,
        command: list[str],
        container_path: str,
        local_dest: str,
        *,
        max_bytes: int,
        transport: str,
    ) -> None:
        """Extract one regular file from a bounded streaming tar command."""
        basename = posixpath.basename(posixpath.normpath(container_path))
        process = None
        timeout_timer = None
        try:
            with tempfile.TemporaryFile() as stderr:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=stderr,
                    stdin=subprocess.DEVNULL,
                )
                if process.stdout is None:
                    raise FileFetchError(f"{transport} pull produced no stream")
                timeout_timer = threading.Timer(
                    _FETCH_TIMEOUT_SECONDS,
                    lambda: process.kill() if process.poll() is None else None,
                )
                timeout_timer.daemon = True
                timeout_timer.start()
                with process.stdout:
                    with tarfile.open(fileobj=process.stdout, mode="r|*") as stream:
                        members = iter(stream)
                        member = next(members, None)
                        if member is None:
                            raise FileFetchError(
                                f"{transport} pull of {container_path!r} returned no entries"
                            )
                        if (
                            posixpath.basename(posixpath.normpath(member.name))
                            != basename
                            or not member.isfile()
                        ):
                            raise FileFetchError(
                                f"{container_path!r} is not a regular file"
                            )
                        if member.size > max_bytes:
                            raise FileFetchError(
                                f"{container_path!r} exceeds the "
                                f"{max_bytes}-byte transfer limit"
                            )
                        source = stream.extractfile(member)
                        if source is None:
                            raise FileFetchError(
                                f"{transport} pull of {container_path!r} "
                                "produced no payload"
                            )
                        with open(local_dest, "wb") as destination:
                            shutil.copyfileobj(
                                source, destination, length=1024 * 1024
                            )
                        if next(members, None) is not None:
                            raise FileFetchError(
                                f"{transport} pull of {container_path!r} "
                                "returned multiple entries"
                            )
                returncode = process.wait(timeout=_FETCH_TIMEOUT_SECONDS)
                if returncode != 0:
                    stderr.seek(0)
                    detail = stderr.read().decode("utf-8", "replace").strip()
                    raise FileFetchError(
                        f"{transport} pull of {container_path!r} failed: {detail}"
                    )
        except subprocess.TimeoutExpired as exc:
            self.environment._remove_local_transfer_target(local_dest)
            raise FileFetchError(
                f"{transport} pull of {container_path!r} timed out"
            ) from exc
        except FileFetchError:
            self.environment._remove_local_transfer_target(local_dest)
            raise
        except (OSError, tarfile.TarError) as exc:
            self.environment._remove_local_transfer_target(local_dest)
            raise FileFetchError(
                f"{transport} pull of {container_path!r} failed: {exc}"
            ) from exc
        finally:
            if timeout_timer is not None:
                timeout_timer.cancel()
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()

    def _fetch_file_with_tar(
        self,
        container_path: str,
        local_dest: str,
        max_bytes: int | None = None,
    ) -> None:
        """Pull one file through raw tar bytes with a header-level size cap."""
        if not self.environment._container_id:
            raise FileFetchError("Docker container not started")
        normalized = posixpath.normpath(container_path)
        if not normalized.startswith("/") or normalized == "/":
            raise FileFetchError(f"invalid container artifact path: {container_path!r}")
        parent = posixpath.dirname(normalized)
        basename = posixpath.basename(normalized)
        command = [
            self.environment._docker_exe,
            "exec",
            self.environment._container_id,
            "tar",
            "-cf",
            "-",
            "-C",
            parent,
            f"./{basename}",
        ]
        if max_bytes is None:
            try:
                with tempfile.TemporaryFile() as archive:
                    result = subprocess.run(
                        command,
                        stdout=archive,
                        stderr=subprocess.PIPE,
                        timeout=_FETCH_TIMEOUT_SECONDS,
                        stdin=subprocess.DEVNULL,
                    )
                    if result.returncode != 0:
                        detail = (result.stderr or b"").decode(
                            "utf-8", "replace"
                        ).strip()
                        raise FileFetchError(
                            f"exec-tar pull of {container_path!r} failed: {detail}"
                        )
                    archive.seek(0)
                    with tarfile.open(fileobj=archive, mode="r:*") as stream:
                        members = stream.getmembers()
                        if len(members) != 1:
                            raise FileFetchError(
                                f"exec-tar pull of {container_path!r} returned "
                                f"{len(members)} entries"
                            )
                        member = members[0]
                        member_name = posixpath.normpath(member.name)
                        if member_name != basename or not member.isfile():
                            raise FileFetchError(
                                f"{container_path!r} is not a regular file"
                            )
                        source = stream.extractfile(member)
                        if source is None:
                            raise FileFetchError(
                                f"exec-tar pull of {container_path!r} produced no payload"
                            )
                        with open(local_dest, "wb") as destination:
                            shutil.copyfileobj(
                                source, destination, length=1024 * 1024
                            )
                return
            except subprocess.TimeoutExpired as exc:
                self.environment._remove_local_transfer_target(local_dest)
                raise FileFetchError(
                    f"exec-tar pull of {container_path!r} timed out"
                ) from exc
            except (OSError, tarfile.TarError) as exc:
                self.environment._remove_local_transfer_target(local_dest)
                raise FileFetchError(
                    f"exec-tar pull of {container_path!r} failed: {exc}"
                ) from exc

        self.environment._fetch_file_from_archive_command(
            command,
            container_path,
            local_dest,
            max_bytes=max_bytes,
            transport="exec-tar",
        )

    def put_file(self, local_source: str, remote_dest: str) -> None:
        """Push one file through docker cp, raw exec-tar, then capped base64."""
        if not self.environment._container_id:
            raise FileFetchError("Docker container not started")
        source = Path(local_source)
        if not source.is_file():
            raise FileFetchError(f"{local_source!r} is not a regular file")
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        expected = (source.stat().st_size, digest.hexdigest())
        try:
            result = subprocess.run(
                [
                    self.environment._docker_exe,
                    "cp",
                    "-L",
                    str(source),
                    f"{self.environment._container_id}:{remote_dest}",
                ],
                capture_output=True,
                text=True,
                timeout=_FETCH_TIMEOUT_SECONDS,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            result = None
        if result is not None and result.returncode == 0:
            if self.environment.fetch_file_metadata(remote_dest) == expected:
                return
            detail = "destination verification failed after a successful copy"
        else:
            detail = "timed out" if result is None else result.stderr.strip()

        logger.info(
            "docker cp push to %r failed (%s) — falling back to raw exec-tar",
            remote_dest, detail,
        )
        self.environment._remove_remote_transfer_target(remote_dest)
        try:
            self.environment._put_file_with_tar(str(source), remote_dest)
            return
        except FileFetchError as tar_error:
            if source.stat().st_size > self.environment._base64_transfer_limit_bytes:
                raise tar_error
            logger.info(
                "exec-tar push to %r failed — using capped base64 fallback",
                remote_dest,
            )
            BaseEnvironment.put_file(self.environment, str(source), remote_dest)

    def put_archive(self, local_archive: str, remote_dir: str) -> None:
        """Extract one trusted host-built tar archive through one Docker exec."""
        if not self.environment._container_id:
            raise FileFetchError("Docker container not started")
        archive = Path(local_archive)
        normalized = posixpath.normpath(remote_dir)
        if not archive.is_file() or not normalized.startswith("/"):
            raise FileFetchError("invalid archive transfer source or destination")
        try:
            with archive.open("rb") as payload:
                with tarfile.open(fileobj=payload, mode="r:*") as stream:
                    for member in stream.getmembers():
                        member_path = posixpath.normpath(member.name)
                        if (
                            not member.isfile()
                            or member_path in ("", ".", "..")
                            or member_path.startswith("../")
                            or member_path.startswith("/")
                        ):
                            raise FileFetchError(
                                "archive push contains an unsafe member"
                            )
            # Reopen after validation. tarfile may leave the buffered reader's
            # raw descriptor ahead of its logical position, and subprocess
            # consumes the raw descriptor passed as stdin.
            with archive.open("rb", buffering=0) as payload:
                result = subprocess.run(
                    [
                        self.environment._docker_exe,
                        "exec",
                        "-i",
                        self.environment._container_id,
                        "tar",
                        "-xf",
                        "-",
                        "-C",
                        normalized,
                    ],
                    stdin=payload,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=_FETCH_TIMEOUT_SECONDS,
                )
            if result.returncode != 0:
                detail = (result.stderr or b"").decode("utf-8", "replace").strip()
                raise FileFetchError(
                    f"archive push to {remote_dir!r} failed: {detail}"
                )
        except subprocess.TimeoutExpired as exc:
            raise FileFetchError(
                f"archive push to {remote_dir!r} timed out"
            ) from exc
        except OSError as exc:
            raise FileFetchError(
                f"archive push to {remote_dir!r} failed: {exc}"
            ) from exc

    def publish_directory_atomic(self, source: str, destination: str) -> bool:
        """Atomically publish or exchange two container directories."""
        source = posixpath.normpath(source)
        destination = posixpath.normpath(destination)
        if (
            not source.startswith("/")
            or not destination.startswith("/")
            or source == destination
        ):
            raise FileFetchError("invalid atomic directory publication paths")
        marker = f"__HERMES_DIRECTORY_{uuid.uuid4().hex[:12]}__"
        script = (
            "import ctypes, os, sys\n"
            "source, destination = sys.argv[1:3]\n"
            "if os.path.lexists(destination):\n"
            "    libc = ctypes.CDLL(None, use_errno=True)\n"
            "    renameat2 = getattr(libc, 'renameat2', None)\n"
            "    if renameat2 is None:\n"
            "        raise OSError('renameat2 is unavailable')\n"
            "    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, "
            "ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]\n"
            "    result = renameat2(-100, os.fsencode(source), -100, "
            "os.fsencode(destination), 2)\n"
            "    if result != 0:\n"
            "        error = ctypes.get_errno()\n"
            "        raise OSError(error, os.strerror(error))\n"
            f"    print('{marker}EXCHANGED')\n"
            "else:\n"
            "    os.rename(source, destination)\n"
            f"    print('{marker}MOVED')\n"
        )
        command = (
            "if command -v python3 >/dev/null 2>&1; then python_bin=python3; "
            "elif command -v python >/dev/null 2>&1; then python_bin=python; "
            "else exit 127; fi; "
            f"\"$python_bin\" -c {shlex.quote(script)} "
            f"{shlex.quote(source)} {shlex.quote(destination)}"
        )
        result = self.environment.execute(
            command,
            timeout=_FETCH_TIMEOUT_SECONDS,
            rewrite_compound_background=False,
        )
        if int(result.get("returncode") or 0) != 0:
            raise FileFetchError(
                f"atomic directory publication failed for {destination!r}"
            )
        outcomes = [
            line.removeprefix(marker)
            for line in (result.get("output") or "").splitlines()
            if line.startswith(marker)
        ]
        if outcomes == ["EXCHANGED"]:
            return True
        if outcomes == ["MOVED"]:
            return False
        raise FileFetchError("atomic directory publication returned invalid output")

    def _remove_remote_transfer_target(self, remote_path: str) -> None:
        if not self.environment._container_id:
            return
        try:
            subprocess.run(
                [
                    self.environment._docker_exe,
                    "exec",
                    self.environment._container_id,
                    "rm",
                    "-f",
                    "--",
                    remote_path,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Could not clean remote transfer target: %s", exc)

    def _put_file_with_tar(self, local_source: str, remote_dest: str) -> None:
        """Push one file through raw tar bytes without buffering it in RAM."""
        if not self.environment._container_id:
            raise FileFetchError("Docker container not started")
        normalized = posixpath.normpath(remote_dest)
        if not normalized.startswith("/") or normalized == "/":
            raise FileFetchError(f"invalid container artifact path: {remote_dest!r}")
        parent = posixpath.dirname(normalized)
        basename = posixpath.basename(normalized)
        source = Path(local_source)
        try:
            source_stat = source.stat()
            with tempfile.TemporaryFile() as archive:
                with tarfile.open(fileobj=archive, mode="w") as stream:
                    member = tarfile.TarInfo(basename)
                    member.size = source_stat.st_size
                    member.mode = source_stat.st_mode & 0o777
                    member.mtime = int(source_stat.st_mtime)
                    with source.open("rb") as payload:
                        stream.addfile(member, payload)
                archive.seek(0)
                result = subprocess.run(
                    [
                        self.environment._docker_exe,
                        "exec",
                        "-i",
                        self.environment._container_id,
                        "tar",
                        "-xf",
                        "-",
                        "-C",
                        parent,
                    ],
                    stdin=archive,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=_FETCH_TIMEOUT_SECONDS,
                )
            if result.returncode != 0:
                detail = (result.stderr or b"").decode("utf-8", "replace").strip()
                raise FileFetchError(
                    f"exec-tar push to {remote_dest!r} failed: {detail}"
                )
        except subprocess.TimeoutExpired as exc:
            raise FileFetchError(
                f"exec-tar push to {remote_dest!r} timed out"
            ) from exc
        except (OSError, tarfile.TarError) as exc:
            raise FileFetchError(
                f"exec-tar push to {remote_dest!r} failed: {exc}"
            ) from exc

