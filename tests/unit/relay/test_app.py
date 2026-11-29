"""Tests for chatsaver/relay/app.py"""

import json

from fastapi.testclient import TestClient

from chatsaver.relay.app import agent_stream, create_relay_app
from chatsaver.relay.core import DONE, FAILED, Relay, RelayRequest

U1 = {"role": "user", "content": "one"}


def sse(text):
    lines = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
    return [json.loads(line) for line in lines if line != "[DONE]"], lines[-1] == "[DONE]"


def content(chunks):
    return "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))


def test_stream_survives_cut_and_outage(relay_client, fake_chatsaver):
    fake_chatsaver.script = ["cut", "down", "ok"]
    response = relay_client.post("/v1/chat/completions", json={"messages": [U1], "stream": True})
    assert response.status_code == 200
    chunks, done = sse(response.text)
    assert done and content(chunks) == "echo: one"
    assert sum(1 for c in chunks if c.get("choices") and c["choices"][0]["delta"].get("role")) == 1
    assert not any(c.get("usage") for c in chunks)  # not asked for
    rid = response.headers["X-Relay-Request"]
    record = relay_client.get(f"/relay/requests/{rid}").json()
    assert record["state"] == "done" and record["reconnects"] == 2 and len(record["errors"]) == 2
    assert record["response"]["message"]["content"] == "echo: one"


def test_usage_and_keepalive(relay_client, fake_chatsaver):
    fake_chatsaver.script = ["slow"]  # long prefill: the agent gets keepalives meanwhile
    body = {"messages": [U1], "stream": True, "stream_options": {"include_usage": True}}
    response = relay_client.post("/v1/chat/completions", json=body)
    assert ": keepalive" in response.text
    chunks, done = sse(response.text)
    assert done and chunks[-1]["usage"] == {"total_tokens": 3}


def test_non_stream(relay_client):
    response = relay_client.post("/v1/chat/completions", json={"messages": [U1], "model": "m"})
    data = response.json()
    assert data["choices"][0]["message"]["content"] == "echo: one"
    assert data["object"] == "chat.completion" and data["usage"] == {"total_tokens": 3}
    assert response.headers["X-Chatsaver-Session"] == "s"


def test_upstream_refusal_keeps_status(relay_client, fake_chatsaver):
    fake_chatsaver.script = [401]
    response = relay_client.post("/v1/chat/completions", json={"messages": [U1], "stream": True})
    assert response.status_code == 401 and response.json()["error"]["message"] == "status 401"
    fake_chatsaver.script = [403]
    response = relay_client.post("/v1/chat/completions", json={"messages": [U1], "seed": 1})
    assert response.status_code == 403


def role():
    return {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}


def token(text, finish=None):
    return {"choices": [{"index": 0, "delta": {"content": text} if text else {}, "finish_reason": finish}]}


async def test_agent_stream_and_restarts(relay_settings, fake_chatsaver):
    relay = Relay(relay_settings, transport=fake_chatsaver)
    req = RelayRequest(relay, {"messages": [U1]}, {}, "k", explicit_key=False)
    req.emit(role())
    req.emit(token("old"))

    shown = agent_stream(relay, req, include_usage=False)
    assert "old" not in await anext(shown) and "old" in await anext(shown)
    req.emit({"_reset": "LLM crashed"})
    req.emit(role())
    req.emit(token("new"))
    # tokens already shown cannot be taken back: that agent must retry
    assert json.loads((await anext(shown))[6:])["error"]["type"] == "chatsaver_reset"

    # an agent that saw nothing stale (only the role chunk) just continues with the new attempt
    other = RelayRequest(relay, {"messages": [U1]}, {}, "o", explicit_key=False)
    other.emit(role())
    quiet = agent_stream(relay, other, include_usage=False)
    assert "assistant" in await anext(quiet)
    for chunk in ({"_reset": "x"}, role(), token("new"), token("", finish="stop")):
        other.emit(chunk)
    other.set_state(DONE)
    rest = [piece async for piece in quiet]
    assert content(sse("".join(rest))[0]) == "new" and rest[-1] == "data: [DONE]\n\n"

    req.emit(token("", finish="stop"))
    req.emit({"choices": [], "usage": {"total_tokens": 1}})
    req.set_state(DONE)
    late = [piece async for piece in agent_stream(relay, req, include_usage=True)]  # the agent's retry
    chunks, done = sse("".join(late))
    assert done and content(chunks) == "new" and chunks[-1]["usage"] == {"total_tokens": 1}

    failed = RelayRequest(relay, {"messages": [U1]}, {}, "f", explicit_key=False)
    failed.set_state(FAILED, "boom")
    assert [json.loads(p[6:])["error"]["message"] async for p in agent_stream(relay, failed, False)] == ["boom"]
    await relay.client.aclose()


def test_bad_requests(relay_client):
    assert relay_client.post("/v1/chat/completions", content=b"{").status_code == 400
    assert relay_client.post("/v1/chat/completions", json={"x": 1}).status_code == 400
    assert relay_client.get("/relay/requests/nope").status_code == 404
    assert relay_client.post("/relay/requests/nope/cancel").status_code == 404


def test_forwarding(relay_client, fake_chatsaver):
    assert relay_client.get("/v1/models").json()["path"] == "/v1/models"
    assert relay_client.get("/upstream/sessions").json()["path"] == "/sessions"
    response = relay_client.post("/v1/chat/completions", json={"messages": [U1], "n": 2})
    assert response.json()["path"] == "/v1/chat/completions"
    fake_chatsaver.down = True
    response = relay_client.get("/upstream/sessions")
    assert response.status_code == 502 and "unreachable" in response.json()["error"]["message"]


def test_monitoring_endpoints(relay_client, fake_chatsaver):
    relay_client.post("/v1/chat/completions", json={"messages": [U1]})
    status = relay_client.get("/relay/status").json()
    assert status["upstream"] == "http://chatsaver:8000" and status["counts"] == {"done": 1}
    assert relay_client.post("/relay/check").json()["ok"] is True
    fake_chatsaver.down = True
    assert relay_client.post("/relay/check").json()["ok"] is False
    listed = relay_client.get("/relay/requests").json()
    assert listed[0]["preview"] == "one" and listed[0]["state"] == "done"
    assert "upstream_down" in [e["event"] for e in relay_client.get("/relay/events").json()]
    assert relay_client.get("/health").json()["role"] == "relay"
    page = relay_client.get("/")
    assert page.status_code == 200 and "chatsaver relay" in page.text


def test_relay_api_key(relay_settings, fake_chatsaver):
    relay_settings.api_key = "secret"
    with TestClient(create_relay_app(relay_settings, transport=fake_chatsaver)) as client:
        assert client.get("/").status_code == 200 and client.get("/health").status_code == 200
        assert client.get("/relay/status").status_code == 401
        assert client.post("/v1/chat/completions", json={"messages": [U1]}).status_code == 401
        ok = client.post("/v1/chat/completions", json={"messages": [U1]}, headers={"Authorization": "Bearer secret"})
        assert ok.status_code == 200
        assert "authorization" not in fake_chatsaver.calls[-1]["headers"]  # relay key stays here
        assert client.get("/relay/status", headers={"X-Api-Key": "secret"}).status_code == 200
