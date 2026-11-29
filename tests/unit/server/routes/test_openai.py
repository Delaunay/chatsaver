"""Tests for chatsaver/server/routes/openai.py"""

import json

U1 = {"role": "user", "content": "one"}


def chat(client, messages, headers=None, **params):
    return client.post("/v1/chat/completions", json={"messages": messages, **params}, headers=headers or {})


def stream_chunks(text):
    lines = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
    return [json.loads(line) for line in lines if line != "[DONE]"], lines[-1] == "[DONE]"


def test_passthrough(client):
    assert client.get("/v1/models").json()["data"][0]["id"] == "fake-model"
    forwarded = client.post("/v1/completions?x=1", json={"prompt": "p"}).json()
    assert forwarded == {"path": "/v1/completions", "echo": {"prompt": "p"}, "query": "x=1"}
    assert client.get("/upstream/health").json() == {"upstream": True}


def test_conversation_is_recognised_without_headers(client, fake_llm):
    first = chat(client, [U1])
    sid = first.headers["X-Chatsaver-Session"]
    answer = first.json()["choices"][0]["message"]
    assert answer["content"] == "echo: one"

    # the client resends the whole conversation, as OpenAI clients do (with fields of its own)
    second = chat(client, [U1, {**answer, "refusal": None}, {"role": "user", "content": "two"}])
    assert second.headers["X-Chatsaver-Session"] == sid
    assert second.headers["X-Chatsaver-Turn"] == "2"
    assert client.get(f"/sessions/{sid}/messages").json()[-1]["content"] == "echo: two"

    # going back to turn 1 and saying something else forks a new session
    fork = chat(client, [U1, answer, {"role": "user", "content": "other"}])
    fid = fork.headers["X-Chatsaver-Session"]
    assert fid != sid
    assert client.get(f"/sessions/{fid}").json()["parent"] == {"session": sid, "turn": 1}

    # an unrelated conversation is a new session
    assert chat(client, [{"role": "user", "content": "new"}]).headers["X-Chatsaver-Session"] not in (sid, fid)


def test_identical_request_reattaches(client, fake_llm):
    first = chat(client, [U1], temperature=0).json()
    second = chat(client, [U1], temperature=0).json()
    assert first["id"] == second["id"]
    assert len(fake_llm.calls) == 1
    chat(client, [U1], temperature=1)  # different params: a new generation
    assert len(fake_llm.calls) == 2


def test_dedup_disabled(client, fake_llm):
    client.app.state.engine.settings.dedup_window = 0
    chat(client, [U1])
    chat(client, [U1])
    assert len(fake_llm.calls) == 2


def test_explicit_headers(client, fake_llm):
    headers = {"X-Chatsaver-Session": "agent", "Idempotency-Key": "k1"}
    first = chat(client, [U1], headers)
    assert first.headers["X-Chatsaver-Session"] == "agent"
    again = chat(client, [{"role": "user", "content": "different"}], headers)
    assert again.json()["id"] == first.json()["id"]  # same key -> same turn
    assert len(fake_llm.calls) == 1


def test_streaming(client):
    response = chat(client, [U1], stream=True, stream_options={"include_usage": True})
    chunks, done = stream_chunks(response.text)
    assert done
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert content == "echo: one"
    assert any(c.get("usage") for c in chunks)

    # usage chunk only when asked for, like OpenAI
    chunks, _ = stream_chunks(chat(client, [{"role": "user", "content": "x"}], stream=True).text)
    assert all(c["choices"] for c in chunks)


def test_stream_reset_then_client_retry(client, fake_llm):
    """The LLM connection drops mid-answer: a plain retry loop, like OpenAI SDKs do, gets a clean answer."""
    fake_llm.script = ["cut", "ok"]
    for _ in range(5):
        chunks, done = stream_chunks(chat(client, [U1], stream=True).text)
        if done:
            break
        assert chunks[-1]["error"]["type"] == "chatsaver_reset"
    assert done
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
    assert content == "echo: one"  # never the partial answer of the failed attempt
    assert len(fake_llm.calls) == 2  # the retries reattached, they did not generate again


def test_explicit_session_in_body(client):
    first = chat(client, [U1], chatsaver_session="mine")
    assert first.headers["X-Chatsaver-Session"] == "mine"
    # the matcher is bypassed: an unrelated conversation goes to the chosen session too
    other = chat(client, [{"role": "user", "content": "unrelated"}], chatsaver_session="mine")
    assert other.headers["X-Chatsaver-Session"] == "mine"
    assert other.headers["X-Chatsaver-Turn"] == "2"
    assert "chatsaver_session" not in client.get("/sessions/mine/turns/2").json()["params"]


def test_multiple_choices_are_forwarded(client):
    assert len(chat(client, [U1], n=2).json()["choices"]) == 2


def test_upstream_failure(client, fake_llm):
    fake_llm.script = [400]
    response = chat(client, [U1])
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "failed"
    assert client.post("/v1/chat/completions", json={}).status_code == 400
    # a failed request is generated again when retried
    assert chat(client, [U1]).status_code == 200


def test_stream_offset_header(client):
    response = chat(client, [U1], stream=True)
    assert response.headers["X-Chatsaver-Offset"] == "0"


def test_keepalive_while_waiting(client, fake_llm, monkeypatch):
    import threading

    import chatsaver.server.routes.openai as routes

    monkeypatch.setattr(routes, "KEEPALIVE", 0.02)
    fake_llm.script = ["hold"]
    threading.Timer(0.3, fake_llm.release.set).start()
    response = chat(client, [U1], stream=True)
    assert ": keepalive" in response.text
    chunks, done = stream_chunks(response.text)
    assert done and "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks) == "echo: one"


def test_forward_authorization(settings, fake_llm):
    from fastapi.testclient import TestClient

    from chatsaver.server.app import create_app

    seen = []
    original = fake_llm.handle_async_request

    async def spy(request):
        seen.append(request.headers.get("authorization"))
        return await original(request)

    fake_llm.handle_async_request = spy

    # no keys anywhere: transparent, the client's header goes to the LLM server
    with TestClient(create_app(settings, transport=fake_llm)) as c:
        c.get("/v1/models", headers={"Authorization": "Bearer client"})
    assert seen[-1] == "Bearer client"

    # chatsaver has its own key: it is checked, never passed on; the LLM's key is used instead
    settings.api_key, settings.upstream_api_key = "front", "back"
    with TestClient(create_app(settings, transport=fake_llm)) as c:
        assert c.get("/v1/models").status_code == 401
        assert c.get("/health").status_code == 200
        auth = {"Authorization": "Bearer front"}
        assert c.get("/v1/models", headers=auth).status_code == 200
        assert seen[-1] == "Bearer back"
        response = c.post("/v1/chat/completions", json={"messages": [U1]}, headers=auth)
        assert response.json()["choices"][0]["message"]["content"] == "echo: one"
        assert seen[-1] == "Bearer back"  # generations too
