"""Verified, serialized migration of legacy Docker containers without losing their state."""
import hashlib
import json
import logging
import os
import subprocess
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Optional
from terminal_backends.environment import get_sandbox_dir
try:
    import fcntl
except ImportError:
    fcntl = None
logger = logging.getLogger(__name__)
_MOUNTS_LABEL_KEY = "hermes-mounts"
_TASK_KEY_LABEL_KEY = "hermes-task-key"
_PROFILE_KEY_LABEL_KEY = "hermes-profile-key"
_EGRESS_LABEL_KEY = "hermes-egress"

class DockerMigration:
    def __init__(self, environment):
        self.environment = environment

    def _remove_stale_config_containers(
        self,
        task_label: str,
        profile_label: str,
        egress_label: str,
        mounts_label: str,
    ) -> Optional[tuple[str, str]]:
        """Remove stale containers and return a reusable migration candidate."""
        fmt = (
            '{{.ID}}\t{{.Label "'
            + _MOUNTS_LABEL_KEY
            + '"}}\t{{.Label "'
            + _EGRESS_LABEL_KEY
            + '"}}\t{{.Label "'
            + _TASK_KEY_LABEL_KEY
            + '"}}\t{{.Label "'
            + _PROFILE_KEY_LABEL_KEY
            + '"}}'
        )
        task_key = self.environment._labels.get(_TASK_KEY_LABEL_KEY, "")
        profile_key = self.environment._labels.get(_PROFILE_KEY_LABEL_KEY, "")
        try:
            result = subprocess.run(
                [
                    self.environment._docker_exe,
                    "ps",
                    "-a",
                    "--filter",
                    "label=hermes-agent=1",
                    "--filter",
                    f"label=hermes-task-id={task_label}",
                    "--filter",
                    f"label=hermes-profile={profile_label}",
                    "--format",
                    fmt,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
                stdin=subprocess.DEVNULL,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.warning("Could not inspect stale Docker containers: %s", exc)
            return
        if result.returncode != 0:
            logger.warning(
                "Could not inspect stale Docker containers: %s",
                result.stderr.strip(),
            )
            return

        owned_containers = self._owned_rows(result.stdout, task_key, profile_key)

        legacy_containers = [item for item in owned_containers if item[3]]
        if legacy_containers:
            with self._legacy_migration_lock(task_label, profile_label) as lock_held:
                if not lock_held:
                    raise RuntimeError(
                        "legacy Docker container migration requires a cross-process "
                        "filesystem lock on this platform"
                    )
                if len(legacy_containers) != 1:
                    raise RuntimeError(
                        "found multiple matching Hermes Docker containers with "
                        "ambiguous ownership; refusing automatic migration"
                    )
                container_id, actual_mounts, actual_egress, _ = legacy_containers[0]
                egress_matches = (
                    actual_egress in {"", "off"}
                    if egress_label == "off"
                    else actual_egress == egress_label
                )
                migrated = self.environment._find_reusable_container(
                    task_label, profile_label, egress_label, mounts_label
                )
                if migrated is not None:
                    if actual_mounts != mounts_label or not egress_matches:
                        raise RuntimeError(
                            "found a legacy Hermes Docker container whose exact "
                            f"task/profile identity cannot be verified ({container_id[:12]}). "
                            "Remove or reset that container before retrying; Hermes will "
                            "not reuse, replace, or race an identity-unknown container."
                        )
                    legacy_mounts_verified = (
                        self._legacy_container_has_expected_mounts(container_id)
                    )
                    if not legacy_mounts_verified:
                        legacy_probe = subprocess.run(
                            [self.environment._docker_exe, "inspect", container_id],
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=10,
                            check=False,
                            stdin=subprocess.DEVNULL,
                        )
                        legacy_is_gone = (
                            legacy_probe.returncode != 0
                            and self.environment._is_container_gone(legacy_probe.stderr or "")
                        )
                        if not legacy_is_gone:
                            raise RuntimeError(
                                "found a legacy Hermes Docker container whose exact "
                                "task/profile identity cannot be verified "
                                f"({container_id[:12]}). Remove or reset that container "
                                "before retrying; Hermes will not reuse, replace, or race "
                                "an identity-unknown container."
                            )
                    removed_legacy = subprocess.run(
                        [self.environment._docker_exe, "rm", "-f", container_id],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=30,
                        check=False,
                        stdin=subprocess.DEVNULL,
                    )
                    if (
                        removed_legacy.returncode != 0
                        and not self.environment._is_container_gone(
                            removed_legacy.stderr or ""
                        )
                    ):
                        raise RuntimeError(
                            "could not remove migrated legacy Docker container "
                            f"{container_id[:12]}: {removed_legacy.stderr.strip()}"
                        )
                    return migrated
                if len(owned_containers) != 1:
                    raise RuntimeError(
                        "found multiple matching Hermes Docker containers with "
                        "ambiguous ownership; refusing automatic migration"
                    )
                if (
                    actual_mounts != mounts_label
                    or not egress_matches
                    or not self._legacy_container_has_expected_mounts(container_id)
                ):
                    raise RuntimeError(
                        "found a legacy Hermes Docker container whose exact task/profile "
                        f"identity cannot be verified ({container_id[:12]}). Remove or "
                        "reset that container before retrying; Hermes will not reuse, "
                        "replace, or race an identity-unknown container."
                    )
                return self._migrate_legacy_container(container_id), "running"

        for container_id, actual_mounts, actual_egress, _ in owned_containers:
            egress_matches = (
                actual_egress in {"", "off"}
                if egress_label == "off"
                else actual_egress == egress_label
            )
            if egress_matches:
                upgraded = self._upgrade_exact_identity(container_id, task_label, profile_label)
                if upgraded is not None:
                    return upgraded
            if actual_mounts == mounts_label and egress_matches:
                continue
            state = self._inspect_value(container_id, "{{.State.Status}}")
            if state not in {"exited", "created", "dead"}:
                logger.info("Keeping an active Docker container with another configuration")
                continue
            removed = subprocess.run(
                [self.environment._docker_exe, "rm", "-f", container_id],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
                stdin=subprocess.DEVNULL,
            )
            if removed.returncode != 0:
                raise RuntimeError(
                    "could not remove stale Docker container "
                    f"{container_id[:12]}: {removed.stderr.strip()}"
                )
            logger.info(
                "Removed stale Docker container %s after identity/config change",
                container_id[:12],
            )


    @staticmethod
    def _owned_rows(output, task_key, profile_key):
        owned_containers: list[tuple[str, str, str, bool]] = []
        for line in output.splitlines():
            parts = line.split("\t")
            if len(parts) != 5:
                raise RuntimeError(
                    "could not verify a matching Docker container's identity"
                )
            (
                container_id,
                actual_mounts,
                actual_egress,
                actual_task_key,
                actual_profile_key,
            ) = parts
            missing_labels = {"", "<no value>"}
            task_key_missing = actual_task_key in missing_labels
            profile_key_missing = actual_profile_key in missing_labels
            if task_key_missing != profile_key_missing:
                raise RuntimeError(
                    "found a Hermes Docker container with incomplete identity labels "
                    f"({container_id[:12]}); refusing to replace or race it"
                )
            legacy_identity = task_key_missing and profile_key_missing
            if not legacy_identity and (
                actual_task_key != task_key or actual_profile_key != profile_key
            ):
                # Sanitized legacy labels can collide. Never remove a container
                # whose exact identity labels belong to another task/profile.
                continue
            owned_containers.append(
                (container_id, actual_mounts, actual_egress, legacy_identity)
            )

        return owned_containers

    def _inspect_value(self, container_id, expression):
        result = subprocess.run(
            [self.environment._docker_exe, "inspect", "--format", expression, container_id],
            capture_output=True, text=True, timeout=10, check=False, stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            raise RuntimeError("could not verify existing Docker container configuration")
        return result.stdout.strip()

    def _upgrade_exact_identity(self, container_id, task_label, profile_label):
        """The upstream environment label is new; preserve an old exact owner's writable layer."""
        label = self._inspect_value(container_id, '{{index .Config.Labels "hermes-environment"}}')
        if label not in {"", "<no value>"}:
            return None
        if not self._legacy_container_has_expected_mounts(container_id):
            raise RuntimeError("legacy Docker managed mounts do not prove exact task/profile identity")
        with self._legacy_migration_lock(task_label, profile_label) as locked:
            if not locked:
                raise RuntimeError("legacy Docker migration requires a filesystem lock")
            existing = self.environment._find_reusable_container(
                task_label, profile_label, self.environment._labels.get(_EGRESS_LABEL_KEY, "off"))
            if existing is not None:
                return existing
            return self._migrate_legacy_container(container_id), "running"

    @contextmanager
    def _legacy_migration_lock(self, task_label: str, profile_label: str):
        """Serialize legacy migration across Hermes processes on this host."""
        if fcntl is None:
            yield False
            return

        lock_dir = get_sandbox_dir() / "docker" / ".locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_key = hashlib.sha256(
            f"{task_label}\0{profile_label}".encode()
        ).hexdigest()
        with open(
            lock_dir / f"{lock_key}.lock", "a+", encoding="utf-8"
        ) as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield True
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)


    def _legacy_container_has_expected_mounts(self, container_id: str) -> bool:
        """Verify legacy ownership from the sandbox-managed persistent mounts."""
        expected = self.environment._managed_persistent_mounts
        if not self.environment._persistent or "/root" not in expected:
            return False
        try:
            result = subprocess.run(
                [
                    self.environment._docker_exe,
                    "inspect",
                    "--format",
                    "{{json .Mounts}}",
                    container_id,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
                stdin=subprocess.DEVNULL,
            )
        except (subprocess.TimeoutExpired, OSError):
            return False
        if result.returncode != 0:
            return False
        try:
            mounts = json.loads(result.stdout)
        except (json.JSONDecodeError, TypeError):
            return False
        if not isinstance(mounts, list):
            return False
        actual = {
            mount.get("Destination"): mount
            for mount in mounts
            if isinstance(mount, dict)
            and isinstance(mount.get("Destination"), str)
        }
        if len(actual) != len(mounts):
            return False

        for destination, (mount_type, source) in expected.items():
            mount = actual.get(destination)
            if mount is None or mount.get("Type") != mount_type:
                return False
            actual_source = (
                mount.get("Name")
                if mount_type == "volume"
                else os.path.normpath(str(mount.get("Source", "")))
            )
            expected_source = (
                source if mount_type == "volume" else os.path.normpath(source)
            )
            if actual_source != expected_source:
                return False
        return True


    def _migrate_legacy_container(self, container_id: str) -> str:
        """Recreate a verified legacy container with exact identity labels."""
        temporary_image = f"hermes-legacy-migration:{uuid.uuid4().hex}"
        replacement_name = f"hermes-{uuid.uuid4().hex[:8]}"
        stop_attempted = False
        replacement_attempted = False
        safe_to_remove_image = True

        def run(*args: str, timeout: int = 30) -> subprocess.CompletedProcess:
            return subprocess.run(
                [self.environment._docker_exe, *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
                stdin=subprocess.DEVNULL,
            )

        def rollback() -> bool:
            try:
                if replacement_attempted:
                    removed_replacement = run("rm", "-f", replacement_name)
                    if (
                        removed_replacement.returncode != 0
                        and not self.environment._is_container_gone(
                            removed_replacement.stderr or ""
                        )
                    ):
                        logger.error(
                            "Could not remove failed Docker replacement %s: %s",
                            replacement_name,
                            removed_replacement.stderr.strip(),
                        )
                        return False
                if stop_attempted:
                    restarted = run("start", container_id)
                    if restarted.returncode != 0:
                        logger.error(
                            "Could not restart legacy Docker container %s after failed "
                            "migration: %s",
                            container_id[:12],
                            restarted.stderr.strip(),
                        )
                        return False
            except (subprocess.TimeoutExpired, OSError) as exc:
                logger.error(
                    "Could not roll back legacy Docker migration for %s: %s",
                    container_id[:12],
                    exc,
                )
                return False
            return True

        try:
            committed = run("commit", container_id, temporary_image, timeout=120)
            if committed.returncode != 0:
                raise RuntimeError(
                    "could not preserve legacy Docker container "
                    f"{container_id[:12]}: {committed.stderr.strip()}"
                )

            stop_attempted = True
            stopped = run("stop", container_id)
            if stopped.returncode != 0:
                if "is not running" in (stopped.stderr or "").lower():
                    stop_attempted = False
                else:
                    raise RuntimeError(
                        "could not stop legacy Docker container "
                        f"{container_id[:12]}: {stopped.stderr.strip()}"
                    )
            self.environment._labels["hermes-migrated-base"] = hashlib.sha256(
                self.environment._image.encode()).hexdigest()[:32]
            label_args = []
            for key, value in self.environment._labels.items():
                label_args.extend(["--label", f"{key}={value}"])
            init_args = (
                []
                if self.environment._image_uses_s6_init
                else ["--init"]
            )
            replacement_attempted = True
            replacement = run(
                "run",
                "-d",
                *init_args,
                "--name",
                replacement_name,
                *label_args,
                "-w",
                self.environment.cwd,
                *self.environment._all_run_args,
                temporary_image,
                "sleep",
                "infinity",
                timeout=120,
            )
            if replacement.returncode != 0 or not replacement.stdout.strip():
                raise RuntimeError(
                    "could not start replacement for legacy Docker container "
                    f"{container_id[:12]}: {replacement.stderr.strip()}"
                )

            removed = run("rm", container_id)
            if removed.returncode != 0 and not self.environment._is_container_gone(
                removed.stderr or ""
            ):
                raise RuntimeError(
                    "could not remove migrated legacy Docker container "
                    f"{container_id[:12]}: {removed.stderr.strip()}"
                )
            logger.info(
                "Migrated legacy Docker container %s to replacement %s",
                container_id[:12],
                replacement.stdout.strip()[:12],
            )
            return replacement.stdout.strip()
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
            if stop_attempted or replacement_attempted:
                safe_to_remove_image = rollback()
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(
                f"could not migrate legacy Docker container {container_id[:12]}: {exc}"
            ) from exc
        finally:
            if safe_to_remove_image:
                try:
                    removed_image = run("image", "rm", "-f", temporary_image)
                    if removed_image.returncode != 0:
                        logger.warning(
                            "Could not remove temporary Docker migration image %s: %s",
                            temporary_image,
                            removed_image.stderr.strip(),
                        )
                except (subprocess.TimeoutExpired, OSError) as exc:
                    logger.warning(
                        "Could not remove temporary Docker migration image %s: %s",
                        temporary_image,
                        exc,
                    )


