"""Tests for chatsaver/server/routes/sessions.py"""

import json


def sse_events(text):
    return [json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:")]


def test_session_crud(client):
    created = client.post("/sessions", json={"session_id": "s1", "system": "sys", "title": "t"}).json()
    assert created["id"] == "s1" and created["turns"] == 0
    assert client.post("/sessions", json={"session_id": "s1"}).json()["id"] == "s1"  # idempotent
    assert [s["id"] for s in client.get("/sessions").json()] == ["s1"]
    assert client.get("/sessions/s1/messages").json() == [{"role": "system", "content": "sys"}]
    assert client.get("/sessions/missing").status_code == 404
    assert client.get("/sessions/..%2Fetc").status_code in (400, 404)


def test_turn_wait(client):
    client.post("/sessions", json={"session_id": "s"})
    turn = client.post("/sessions/s/turns", json={"messages": [{"role": "user", "content": "hi"}], "wait": True})
    assert turn.json()["status"]["state"] == "done"
    assert turn.json()["response"]["message"]["content"] == "echo: hi"
    assert client.get("/sessions/s/messages").json()[-1]["content"] == "echo: hi"


def test_turn_stream_and_resume(client):
    client.post("/sessions", json={"session_id": "s"})
    body = {"messages": [{"role": "user", "content": "hi"}], "stream": True, "request_id": "r1"}
    events = sse_events(client.post("/sessions/s/turns", json=body).text)
    assert events[-1]["type"] == "end" and events[-1]["state"] == "done"

    # reconnect from offset 2 (query) or with Last-Event-ID: 1
    assert sse_events(client.get("/sessions/s/turns/1/events?offset=2").text) == events[2:]
    assert sse_events(client.get("/sessions/s/turns/1/events", headers={"Last-Event-ID": "1"}).text) == events[2:]

    # resubmitting the same request_id does not generate again
    again = client.post("/sessions/s/turns", json={**body, "stream": False}).json()
    assert again["turn"] == 1


def test_busy_retry_cancel(client, fake_llm, wait_for):
    fake_llm.script = ["hold"]
    client.post("/sessions", json={"session_id": "s"})
    client.post("/sessions/s/turns", json={"messages": [{"role": "user", "content": "a"}]})
    wait_for(lambda: client.get("/sessions/s/turns/1").json()["status"]["state"] == "running")
    assert client.post("/sessions/s/turns", json={"messages": [{"role": "user", "content": "b"}]}).status_code == 409
    assert client.post("/sessions/s/turns/1/retry").status_code == 409

    assert client.post("/sessions/s/turns/1/cancel").json()["cancelled"] is True
    assert client.get("/sessions/s/turns/1").json()["status"]["state"] == "cancelled"

    fake_llm.release.set()
    client.post("/sessions/s/turns/1/retry")
    wait_for(lambda: client.get("/sessions/s/turns/1").json()["status"]["state"] == "done")
    assert client.get("/sessions/s/turns/99").status_code == 404
