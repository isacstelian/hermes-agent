import asyncio
from pathlib import Path
from types import SimpleNamespace
import pytest
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, MessageEvent, SendResult
from gateway.session import SessionSource, build_session_key
from tests.gateway.test_magic_remote_media import _FakeRemoteEnv

class _SessionKeyedAdapter(BasePlatformAdapter):
    """Adapter whose session store maps session_key -> agent session_id."""

    def __init__(self, session_id):
        super().__init__(PlatformConfig(enabled=True, token="fake"), Platform.TELEGRAM)
        self.documents: list = []
        self.sent: list = []
        self._session_store = SimpleNamespace(peek_session_id=lambda key: session_id)

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append(content)
        return SendResult(success=True, message_id="m")

    async def send_typing(self, chat_id, metadata=None) -> None:
        return None

    async def send_document(self, chat_id, file_path, caption=None, **kwargs) -> SendResult:
        self.documents.append(str(file_path))
        return SendResult(success=True, message_id="doc")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


async def _hold_typing(_chat_id, interval=2.0, metadata=None, stop_event=None):
    if stop_event is not None:
        await stop_event.wait()
    else:
        await asyncio.Event().wait()


class TestSandboxLookupUsesTheAgentSessionId:
    """The sandbox is keyed by session_id, not by the gateway session_key.

    Regression: delivery looked the sandbox up under the session_key, missed a
    live container, and reported "no active docker terminal session" for a
    file that was sitting right there (observed in production 2026-08-18).
    """

    def test_adapter_maps_session_key_through_the_store(self):
        adapter = _SessionKeyedAdapter("20260815_234319_ef1efe4b")

        assert adapter.agent_task_id_for_session("telegram:123") == (
            "20260815_234319_ef1efe4b"
        )

    def test_adapter_falls_back_to_the_raw_key_without_a_store(self):
        adapter = _SessionKeyedAdapter("ignored")
        adapter._session_store = None

        assert adapter.agent_task_id_for_session("telegram:123") == "telegram:123"

    @pytest.mark.asyncio
    async def test_container_file_is_delivered_under_the_session_id(
        self, tmp_path, monkeypatch
    ):
        session_id = "20260815_234319_ef1efe4b"
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.setattr(
            "gateway.platforms.base.DOCUMENT_CACHE_DIR", tmp_path / "doc_cache"
        )
        env = _FakeRemoteEnv({"/root/incasari_dristor.csv": b"lucrator,total\n"})
        # The env is registered ONLY under the agent's session id — exactly the
        # production shape that made the session_key lookup fail.
        monkeypatch.setattr(
            "terminal_backends.lifecycle.get_active_env",
            lambda task_id: env if task_id == session_id else None,
        )

        adapter = _SessionKeyedAdapter(session_id)
        adapter._keep_typing = _hold_typing

        async def handler(_event):
            return "Raportul e gata.\nMEDIA:/root/incasari_dristor.csv"

        adapter.set_message_handler(handler)
        event = MessageEvent(
            text="raport",
            source=SessionSource(
                platform=Platform.TELEGRAM, chat_id="111", chat_type="dm"
            ),
            message_id="m1",
        )

        await adapter._process_message_background(
            event, build_session_key(event.source)
        )

        assert len(adapter.documents) == 1, adapter.sent
        assert Path(adapter.documents[0]).read_bytes() == b"lucrator,total\n"
        assert all("Couldn't deliver" not in s for s in adapter.sent), adapter.sent

    @pytest.mark.asyncio
    async def test_first_turn_rebinds_lease_after_session_id_is_created(
        self, tmp_path, monkeypatch
    ):
        current_session = [None]
        session_id = "20260902_120000_deadbeef"
        acquired = []
        released = []
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.setattr(
            "gateway.platforms.base.DOCUMENT_CACHE_DIR", tmp_path / "doc_cache"
        )
        env = _FakeRemoteEnv({"/root/first-turn.pdf": b"%PDF-first-turn"})
        monkeypatch.setattr(
            "terminal_backends.lifecycle.get_active_env",
            lambda task_id: env if task_id == session_id else None,
        )
        monkeypatch.setattr(
            "terminal_backends.lifecycle.acquire_environment_lease",
            lambda task_id: acquired.append(task_id)
            or SimpleNamespace(
                requested_task_id=task_id,
                release=lambda: released.append(task_id),
            ),
        )
        adapter = _SessionKeyedAdapter(None)
        adapter._session_store = SimpleNamespace(
            peek_session_id=lambda _key: current_session[0]
        )
        adapter._keep_typing = _hold_typing

        async def handler(_event):
            current_session[0] = session_id
            return "MEDIA:/root/first-turn.pdf"

        adapter.set_message_handler(handler)
        event = MessageEvent(
            text="raport",
            source=SessionSource(platform=Platform.TELEGRAM, chat_id="111"),
        )
        session_key = build_session_key(event.source)

        await adapter._process_message_background(event, session_key)

        assert acquired == [session_key, session_id]
        assert released == [session_key, session_id]
        assert len(adapter.documents) == 1, adapter.sent
        assert Path(adapter.documents[0]).read_bytes() == b"%PDF-first-turn"

    @pytest.mark.asyncio
    async def test_first_turn_compression_keeps_artifact_task_environment(
        self, tmp_path, monkeypatch
    ):
        current_session = [None]
        run_session_id = "20260902_120000_first"
        compressed_session_id = "20260902_120100_child"
        acquired = []
        released = []
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.setattr(
            "gateway.platforms.base.DOCUMENT_CACHE_DIR", tmp_path / "doc_cache"
        )
        env = _FakeRemoteEnv({"/root/first-turn.pdf": b"%PDF-first-turn"})
        monkeypatch.setattr(
            "terminal_backends.lifecycle.get_active_env",
            lambda task_id: env if task_id == run_session_id else None,
        )
        monkeypatch.setattr(
            "terminal_backends.lifecycle.acquire_environment_lease",
            lambda task_id: acquired.append(task_id)
            or SimpleNamespace(
                requested_task_id=task_id,
                release=lambda: released.append(task_id),
            ),
        )
        adapter = _SessionKeyedAdapter(None)
        adapter._session_store = SimpleNamespace(
            peek_session_id=lambda _key: current_session[0]
        )
        adapter._keep_typing = _hold_typing

        async def handler(event):
            setattr(event, "_artifact_task_id", run_session_id)
            current_session[0] = compressed_session_id
            return "MEDIA:/root/first-turn.pdf"

        adapter.set_message_handler(handler)
        event = MessageEvent(
            text="raport",
            source=SessionSource(platform=Platform.TELEGRAM, chat_id="111"),
        )
        session_key = build_session_key(event.source)

        await adapter._process_message_background(event, session_key)

        assert acquired == [session_key, run_session_id]
        assert released == [session_key, run_session_id]
        assert len(adapter.documents) == 1, adapter.sent
        assert Path(adapter.documents[0]).read_bytes() == b"%PDF-first-turn"

    @pytest.mark.asyncio
    async def test_session_rotation_keeps_pre_rotation_artifact_environment(
        self, tmp_path, monkeypatch
    ):
        old_session = "session-before-compression"
        current_session = [old_session]
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.setattr(
            "gateway.platforms.base.DOCUMENT_CACHE_DIR", tmp_path / "doc_cache"
        )
        env = _FakeRemoteEnv({"/root/report.pdf": b"%PDF-old-session"})
        monkeypatch.setattr(
            "terminal_backends.lifecycle.get_active_env",
            lambda task_id: env if task_id == old_session else None,
        )
        adapter = _SessionKeyedAdapter(old_session)
        adapter._session_store = SimpleNamespace(
            peek_session_id=lambda _key: current_session[0]
        )
        adapter._keep_typing = _hold_typing

        async def handler(_event):
            current_session[0] = "session-after-compression"
            return "MEDIA:/root/report.pdf"

        adapter.set_message_handler(handler)
        event = MessageEvent(
            text="raport",
            source=SessionSource(platform=Platform.TELEGRAM, chat_id="111"),
        )

        await adapter._process_message_background(
            event, build_session_key(event.source)
        )

        assert len(adapter.documents) == 1, adapter.sent
        assert Path(adapter.documents[0]).read_bytes() == b"%PDF-old-session"

    @pytest.mark.asyncio
    async def test_adapter_holds_environment_lease_through_delivery(self, monkeypatch):
        session_id = "session-with-artifact"
        acquired = []
        released = []
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.setattr(
            "terminal_backends.lifecycle.acquire_environment_lease",
            lambda task_id: acquired.append(task_id)
            or SimpleNamespace(release=lambda: released.append(task_id)),
        )
        adapter = _SessionKeyedAdapter(session_id)
        adapter._keep_typing = _hold_typing
        adapter.set_message_handler(lambda _event: asyncio.sleep(0, result="done"))
        event = MessageEvent(
            text="run",
            source=SessionSource(
                platform=Platform.TELEGRAM, chat_id="111", chat_type="dm"
            ),
        )

        await adapter._process_message_background(
            event, build_session_key(event.source)
        )

        assert acquired == [session_id]
        assert released == [session_id]


