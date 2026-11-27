"""Tests for chatsaver/server/routes/llm.py"""


def test_no_launched_llm(client):
    assert client.get("/llm").status_code == 404
    assert client.post("/llm/restart").status_code == 404
