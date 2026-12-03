"""Magic Connect/Crisp continuation stays on native admission and its compression lineage."""
import json
import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.gateway.test_responses_compressed_chain import _compressing_app
from tests.fixtures.storage_holder import raw_holder


@pytest.mark.asyncio
async def test_responses_header_resumes_but_body_id_does_not_authorize_history(api, owner):
    api._api_key = "synthetic-continuation-key"
    calls, histories = [], []
    headers = {"Authorization": "Bearer synthetic-continuation-key"}
    app = _compressing_app(api, owner, calls)
    handler = owner.runner._handle_message

    async def capture(event):
        from gateway.session_api_turn import api_execution
        histories.append(api_execution.get()['history'])
        return await handler(event)

    owner.runner._handle_message = capture
    async with TestClient(TestServer(app)) as client:
        first = await client.post("/v1/responses", json={"input": "one", "session_id": "magic-session"}, headers=headers)
        assert first.status == 200, await first.text()
        for text, extra in [("two", {"X-Hermes-Session-Id": "magic-session"}), ("three", {})]:
            body = {"input": text, "session_id": "magic-session", "conversation_history": []}
            response = await client.post("/v1/responses", json=body, headers={**headers, **extra})
            assert response.status == 200, await response.text()
    rows = raw_holder(owner.persistence)._read_all(
        "SELECT target_session_id, payload_json FROM session_admissions WHERE principal_id='api' ORDER BY rowid", ())
    assert {row['target_session_id'] for row in rows} == {"magic-session"}
    assert histories == [[], None, []]
    assert calls == ['one', 'two', 'three']


@pytest.mark.asyncio
async def test_responses_empty_explicit_history_keeps_previous_response_chain(api, owner):
    calls = []
    async with TestClient(TestServer(_compressing_app(api, owner, calls))) as client:
        first = await client.post('/v1/responses', json={'input': 'one'})
        assert first.status == 200
        initial = await first.json()
        second = await client.post('/v1/responses', json={
            'input': 'two', 'previous_response_id': initial['id'], 'conversation_history': []})
        assert second.status == 200, await second.text()
    roots = raw_holder(owner.persistence)._read_all(
        "SELECT target_session_id FROM session_admissions WHERE principal_id='api'", ())
    assert len({row['target_session_id'] for row in roots}) == 1
    assert calls == ['one', 'two']


@pytest.mark.asyncio
async def test_responses_header_continuation_requires_configured_authentication(api, owner):
    calls = []
    async with TestClient(TestServer(_compressing_app(api, owner, calls))) as client:
        response = await client.post('/v1/responses', json={'input': 'one'},
                                     headers={'X-Hermes-Session-Id': 'magic-session'})
        assert response.status == 403
    assert calls == []
