"""Crisp's /v1/runs history contracts, ported from e52545d0cf to native admission."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.run_turn_runner import TurnRunner
from gateway.session_results import execution_result
from gateway.turn_context import TurnContext
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import async_wait_until


async def _run_with_history(api, owner, history):
    seen = []
    committed = []

    async def handle(event):
        row, = owner.persistence.admissions.list(session_id=event.source.chat_id)
        committed.append(owner.persistence.admissions.get(admission_id=row.admission_id))
        # Exercise the turn's real history selection against the stored transcript.
        turn = TurnRunner(owner.runner, TurnContext(
            message=event.text, session_id=event.source.chat_id, session_key='api',
            history=conversation(owner.persistence, event.source.chat_id)))
        loaded, _, _ = turn._load_turn_history(SimpleNamespace(), False)
        seen.append([{key: message[key] for key in ('role', 'content')} for message in loaded])
        execution_result.get()['result'] = {'final_response': 'done', 'messages': [
            *loaded, {'role': 'user', 'content': event.text}, {'role': 'assistant', 'content': 'done'}]}
        return 'done'

    owner.runner._handle_message = handle
    api._api_key = 'synthetic-run-history-key'
    headers = {'Authorization': 'Bearer synthetic-run-history-key', 'X-Hermes-Session-Id': 'explicit-session'}
    app = web.Application()
    app.router.add_post('/v1/runs', api._handle_runs)
    app.router.add_get('/v1/runs/{run_id}', api._handle_get_run)
    async with TestClient(TestServer(app)) as client:
        response = await client.post('/v1/runs', json={
            'input': 'fresh turn', 'session_id': 'explicit-session', 'conversation_history': history}, headers=headers)
        assert response.status == 202, await response.text()
        run_id = (await response.json())['run_id']
        await async_wait_until(lambda: run_id not in api._active_run_tasks)
        status = await client.get(f'/v1/runs/{run_id}', headers=headers)
        assert status.status == 200
        assert (await status.json())['status'] == 'completed'
    return seen, committed[0]


@pytest.mark.asyncio
async def test_empty_run_history_resumes_session_without_replacing_transcript(api, owner):
    stored_history = [{'role': 'user', 'content': 'stored history'}]
    seed_session(owner.persistence, 'explicit-session', 'api_server')
    seed_messages(owner.persistence, 'explicit-session', *stored_history)
    before = transcript_rows(owner.persistence, 'explicit-session')

    seen, row = await _run_with_history(api, owner, [])

    assert seen == [stored_history]
    assert row.payload['api_turn_v1']['history'] is None
    assert row.payload['api_turn_v1']['settings']['session_history_delivery'] == '1'
    assert transcript_rows(owner.persistence, 'explicit-session') == before


@pytest.mark.asyncio
async def test_nonempty_run_history_is_authoritative_and_persisted(api, owner, monkeypatch):
    explicit_history = [{'role': 'user', 'content': 'explicit history'}]
    seed_session(owner.persistence, 'explicit-session', 'api_server')
    seed_messages(owner.persistence, 'explicit-session', {'role': 'user', 'content': 'stored history'})
    load = AsyncMock(side_effect=AssertionError('explicit history must not reload the transcript'))
    monkeypatch.setattr(api, '_conversation_history_for_session', load)

    seen, row = await _run_with_history(api, owner, explicit_history)

    assert seen == [explicit_history]
    load.assert_not_awaited()
    # Native admission persists caller history until execution, then retires the payload.
    # The old adapter instead replaced the session transcript after executing the turn.
    assert row.payload['api_turn_v1']['history'] == explicit_history
    assert row.payload['api_turn_v1']['settings']['session_history_delivery'] == ''
