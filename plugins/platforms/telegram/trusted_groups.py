"""Profile-local trusted-admin group enrollment (Magic patch f854bf6c0a)."""

import json
import logging
import os
import re
import stat
import tempfile
import threading
from pathlib import Path as _Path
from typing import Any, Optional

from agent.redact import redact_sensitive_text
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)


class TrustedGroups:
    _AUTO_AUTHORIZED_GROUPS_FILENAME = "telegram-auto-authorized-groups.json"
    _auto_authorized_groups_lock = threading.RLock()

    def __init__(self, adapter):
        self.adapter = adapter
        self._hermes_home = get_hermes_home()
        self._active_telegram_auto_authorized_groups = set()
        self._revoked_telegram_auto_authorized_groups = set()

    def allowed_chats(self, key: str) -> set[str]:
        raw = self.adapter.config.extra.get(key) or []
        values = raw if isinstance(raw, list) else str(raw).split(",")
        return {str(value).strip() for value in values if str(value).strip()} | self._active_telegram_auto_authorized_group_ids()

    def admits(self, chat_id: str, chat_type: str) -> bool:
        if not self._telegram_auto_allow_groups_from_trusted_adders():
            return True
        normalized = str(chat_type or "").split(".")[-1].lower()
        if normalized in {"group", "supergroup", "forum", "channel"} or re.fullmatch(r"-\d+", str(chat_id)):
            return normalized in {"group", "supergroup", "forum"} and str(chat_id) in self.allowed_chats("allowed_chats") | self.allowed_chats("group_allowed_chats")
        return True

    @staticmethod
    def _strict_telegram_user_ids(raw: object) -> set[int]:
        """Parse trusted Telegram actor IDs, rejecting the whole malformed value."""
        if not isinstance(raw, list):
            return set()
        parsed: set[int] = set()
        for value in raw:
            if isinstance(value, bool):
                return set()
            if isinstance(value, int):
                user_id = value
            elif isinstance(value, str) and value.strip().isdigit():
                user_id = int(value.strip())
            else:
                return set()
            if user_id <= 0:
                return set()
            parsed.add(user_id)
        return parsed

    def _telegram_auto_allow_groups_from_trusted_adders(self) -> bool:
        """Return the strict opt-in flag; malformed values always disable it."""
        configured = self.adapter.config.extra.get("auto_allow_groups_from_trusted_adders")
        if isinstance(configured, bool):
            return configured
        if isinstance(configured, str):
            normalized = configured.strip().lower()
            if normalized in {"true", "1", "yes", "on"}:
                return True
            if normalized in {"false", "0", "no", "off", ""}:
                return False
        return False

    def _telegram_trusted_group_adders(self) -> set[int]:
        """Return trusted actor IDs from the config-only list."""
        configured = self.adapter.config.extra.get("trusted_group_adders")
        return self._strict_telegram_user_ids(configured)

    def _telegram_auto_authorized_groups_path(self) -> _Path:
        """Return the profile-local path used for non-secret enrollment state."""
        # A few narrow unit fixtures instantiate with object.__new__; retaining
        # dynamic resolution only for those incomplete objects keeps them safe
        # without weakening real adapters' construction-time profile binding.
        hermes_home = getattr(self, "_hermes_home", None)
        if not isinstance(hermes_home, _Path):
            hermes_home = get_hermes_home()
        return hermes_home / "state" / self._AUTO_AUTHORIZED_GROUPS_FILENAME

    @staticmethod
    def _validated_auto_authorized_chat_ids(payload: object) -> Optional[set[str]]:
        """Validate the complete persisted schema, returning None when malformed."""
        if not isinstance(payload, dict) or set(payload) != {"chat_ids"}:
            return None
        raw_chat_ids = payload.get("chat_ids")
        if not isinstance(raw_chat_ids, list):
            return None
        chat_ids: set[str] = set()
        for value in raw_chat_ids:
            if (
                not isinstance(value, str)
                or not re.fullmatch(r"-\d+", value)
                or int(value) >= 0
            ):
                return None
            chat_ids.add(value)
        return chat_ids

    def _load_telegram_auto_authorized_groups(self) -> tuple[set[str], bool]:
        path = self._telegram_auto_authorized_groups_path()
        try:
            parent_stat = path.parent.lstat()
        except FileNotFoundError:
            return set(), True
        except OSError:
            return set(), False
        if path.parent.is_symlink() or not stat.S_ISDIR(parent_stat.st_mode):
            logger.warning("[%s] Ignoring unsafe Telegram group state directory", self.adapter.name)
            return set(), False
        try:
            path_stat = path.lstat()
        except FileNotFoundError:
            return set(), True
        except OSError:
            return set(), False
        if path.is_symlink() or not stat.S_ISREG(path_stat.st_mode):
            logger.warning("[%s] Ignoring unsafe Telegram auto-authorized group state", self.adapter.name)
            return set(), False
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, ValueError):
            logger.warning("[%s] Ignoring invalid Telegram auto-authorized group state", self.adapter.name)
            return set(), False
        chat_ids = self._validated_auto_authorized_chat_ids(payload)
        if chat_ids is None:
            logger.warning("[%s] Ignoring invalid Telegram auto-authorized group state", self.adapter.name)
            return set(), False
        return chat_ids, True

    def _telegram_auto_authorized_groups(self) -> set[str]:
        """Read persisted grant candidates, failing closed to an empty set."""
        groups, valid = self._load_telegram_auto_authorized_groups()
        return groups if valid else set()

    def _active_telegram_auto_authorized_group_ids(self) -> set[str]:
        """Return this adapter's currently Bot-API-validated dynamic grants."""
        active = getattr(self, "_active_telegram_auto_authorized_groups", None)
        return active if isinstance(active, set) else set()

    def _revoked_telegram_auto_authorized_group_ids(self) -> set[str]:
        """Return process-local revocations that durable state cannot override."""
        revoked = getattr(self, "_revoked_telegram_auto_authorized_groups", None)
        if not isinstance(revoked, set):
            revoked = set()
            self._revoked_telegram_auto_authorized_groups = revoked
        return revoked

    def _telegram_auto_authorized_group_event_active(self, source: Any) -> bool:
        """Fail-closed signal for plugins consuming a validated dynamic grant."""
        if not self._telegram_auto_allow_groups_from_trusted_adders():
            return False
        if getattr(source, "chat_type", None) != "group":
            return False
        chat_id = getattr(source, "chat_id", None)
        if not isinstance(chat_id, str) or not re.fullmatch(r"-\d+", chat_id):
            return False
        if int(chat_id) >= 0:
            return False
        return chat_id in self._active_telegram_auto_authorized_group_ids()

    @staticmethod
    def _supports_posix_group_state_security() -> bool:
        """Return whether chmod and directory fsync semantics are available."""
        return os.name != "nt"

    def _write_telegram_auto_authorized_groups(self, chat_ids: set[str]) -> None:
        """Atomically persist only validated chat IDs with owner-only permissions."""
        if self._validated_auto_authorized_chat_ids({"chat_ids": sorted(chat_ids)}) is None:
            raise ValueError("invalid Telegram auto-authorized group state")
        path = self._telegram_auto_authorized_groups_path()
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        parent_stat = path.parent.lstat()
        if path.parent.is_symlink() or not stat.S_ISDIR(parent_stat.st_mode):
            raise OSError("unsafe Telegram group state directory")
        use_posix_security = self._supports_posix_group_state_security()
        if use_posix_security:
            os.chmod(path.parent, 0o700)
        try:
            path_stat = path.lstat()
        except FileNotFoundError:
            pass
        else:
            if path.is_symlink() or not stat.S_ISREG(path_stat.st_mode):
                raise OSError("unsafe Telegram auto-authorized group state")
        fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                if use_posix_security:
                    os.fchmod(handle.fileno(), 0o600)
                json.dump({"chat_ids": sorted(chat_ids)}, handle, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            if not stat.S_ISREG(os.lstat(tmp_path).st_mode):
                raise OSError("unsafe Telegram group state temporary file")
            os.replace(tmp_path, path)
            if use_posix_security:
                directory_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("Could not remove Telegram group state temporary file", exc_info=True)
            raise

    def _update_telegram_auto_authorized_group(self, chat_id: str, *, allowed: bool) -> bool:
        with self._auto_authorized_groups_lock:
            chat_ids, valid = self._load_telegram_auto_authorized_groups()
            if not valid:
                return False
            updated = set(chat_ids)
            if allowed:
                updated.add(chat_id)
            else:
                updated.discard(chat_id)
            if updated != chat_ids:
                self._write_telegram_auto_authorized_groups(updated)
            return True

    async def _reconcile_telegram_auto_authorized_groups(self) -> None:
        """Activate durable grants only while the bot is still an administrator."""
        active = self._active_telegram_auto_authorized_group_ids()
        with self._auto_authorized_groups_lock:
            active.clear()
            if not self._telegram_auto_allow_groups_from_trusted_adders():
                return
            chat_ids, valid = self._load_telegram_auto_authorized_groups()
        bot = getattr(self.adapter, "_bot", None)
        bot_id = getattr(bot, "id", None)
        if not valid or isinstance(bot_id, bool) or not isinstance(bot_id, int):
            return
        for chat_id in sorted(chat_ids):
            try:
                member = await bot.get_chat_member(chat_id, bot_id)
            except Exception as exc:  # health: allow BLE001 -- SDK boundary logs redacted diagnostics; raw tracebacks may disclose bot tokens
                logger.warning(
                    "[%s] Could not validate persisted Telegram group %s: %s",
                    self.adapter.name,
                    chat_id,
                    redact_sensitive_text(str(exc), force=True),
                )
                continue
            status = str(getattr(member, "status", "")).split(".")[-1].lower()
            if status == "administrator":
                # A demotion may have revoked the durable candidate while the
                # Bot API check was in flight. Recheck and activate under the
                # same lock as enrollment, revocation, and migration so the
                # last operation always determines the live grant.
                with self._auto_authorized_groups_lock:
                    durable, durable_valid = self._load_telegram_auto_authorized_groups()
                    revoked = self._revoked_telegram_auto_authorized_group_ids()
                    if durable_valid and chat_id in durable and chat_id not in revoked:
                        active.add(chat_id)

    async def _handle_my_chat_member(
        self,
        update: Any,
        context: Any,
    ) -> None:
        """Enroll or revoke a group from a validated MY_CHAT_MEMBER transition."""
        del context
        membership = getattr(update, "my_chat_member", None)
        chat = getattr(membership, "chat", None)
        chat_type = str(getattr(chat, "type", "")).split(".")[-1].lower()
        if chat_type not in {"group", "supergroup"}:
            return

        chat_id = str(getattr(chat, "id", ""))
        if not re.fullmatch(r"-\d+", chat_id):
            return
        old_member = getattr(membership, "old_chat_member", None)
        new_member = getattr(membership, "new_chat_member", None)
        old_status = str(getattr(old_member, "status", "")).split(".")[-1].lower()
        new_status = str(getattr(new_member, "status", "")).split(".")[-1].lower()
        non_admin_statuses = {"member", "restricted", "left", "kicked"}

        should_revoke = False
        try:
            with self._auto_authorized_groups_lock:
                active = self._active_telegram_auto_authorized_group_ids()
                if new_status in non_admin_statuses:
                    should_revoke = True
                elif new_status != "administrator":
                    durable, durable_valid = self._load_telegram_auto_authorized_groups()
                    should_revoke = chat_id in active or (
                        durable_valid and chat_id in durable
                    )
                if should_revoke:
                    self._revoked_telegram_auto_authorized_group_ids().add(chat_id)
                    active.discard(chat_id)
                    self._update_telegram_auto_authorized_group(chat_id, allowed=False)
        except Exception as exc:  # health: allow BLE001 -- SDK boundary logs redacted diagnostics; raw tracebacks may disclose bot tokens
            logger.warning(
                "[%s] Could not persist Telegram group revocation: %s",
                self.adapter.name,
                redact_sensitive_text(str(exc), force=True),
            )
        if should_revoke:
            return
        if old_status not in non_admin_statuses or new_status != "administrator":
            return
        bot_id = getattr(self.adapter._bot, "id", None)
        target_id = getattr(getattr(new_member, "user", None), "id", None)
        if isinstance(bot_id, bool) or not isinstance(bot_id, int) or target_id != bot_id:
            return
        if not self._telegram_auto_allow_groups_from_trusted_adders():
            return

        actor_id = getattr(getattr(membership, "from_user", None), "id", None)
        if isinstance(actor_id, bool) or not isinstance(actor_id, int):
            return
        if actor_id not in self._telegram_trusted_group_adders():
            return
        try:
            with self._auto_authorized_groups_lock:
                persisted = self._update_telegram_auto_authorized_group(
                    chat_id, allowed=True
                )
                if persisted:
                    self._revoked_telegram_auto_authorized_group_ids().discard(chat_id)
                    self._active_telegram_auto_authorized_group_ids().add(chat_id)
        except Exception as exc:  # health: allow BLE001 -- SDK boundary logs redacted diagnostics; raw tracebacks may disclose bot tokens
            logger.warning(
                "[%s] Could not persist Telegram group enrollment: %s",
                self.adapter.name,
                redact_sensitive_text(str(exc), force=True),
            )
            return

    async def _handle_chat_migration(
        self,
        update: Any,
        context: Any,
    ) -> None:
        """Move only a durable dynamic grant when a basic group becomes a supergroup."""
        del context
        message = getattr(update, "effective_message", None)
        chat = getattr(message, "chat", None)
        chat_type = str(getattr(chat, "type", "")).split(".")[-1].lower()
        old_chat_id = str(getattr(chat, "id", ""))
        new_chat_id = str(getattr(message, "migrate_to_chat_id", ""))
        if (
            chat_type != "group"
            or not re.fullmatch(r"-\d+", old_chat_id)
            or not re.fullmatch(r"-\d+", new_chat_id)
            or int(old_chat_id) >= 0
            or int(new_chat_id) >= 0
        ):
            return

        active = self._active_telegram_auto_authorized_group_ids()
        try:
            with self._auto_authorized_groups_lock:
                was_active = old_chat_id in active
                revoked = self._revoked_telegram_auto_authorized_group_ids()
                revoked.add(old_chat_id)
                active.discard(old_chat_id)
                chat_ids, valid = self._load_telegram_auto_authorized_groups()
                if not valid or old_chat_id not in chat_ids:
                    return
                migrated = set(chat_ids)
                migrated.discard(old_chat_id)
                migrated.add(new_chat_id)
                self._write_telegram_auto_authorized_groups(migrated)
                revoked.discard(new_chat_id)
                if was_active:
                    active.add(new_chat_id)
        except Exception as exc:  # health: allow BLE001 -- SDK boundary logs redacted diagnostics; raw tracebacks may disclose bot tokens
            logger.warning(
                "[%s] Could not persist Telegram group migration: %s",
                self.adapter.name,
                redact_sensitive_text(str(exc), force=True),
            )
            return


