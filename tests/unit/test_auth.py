"""Tests for chatsaver/auth.py"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from chatsaver.auth import RequireKey, is_public, key_matches, request_key


def test_request_key():
    assert request_key({"authorization": "Bearer abc"}) == "abc"
    assert request_key({"authorization": "bearer  abc "}) == "abc"
    assert request_key({"x-api-key": "k"}) == "k"
    assert request_key({}) is None
    assert key_matches("a", "a") and not key_matches("a", "b") and not key_matches(None, "a")


def test_is_public():
    public = ("/health", "/", "/assets/")
    assert is_public("/health", public) and is_public("/", public) and is_public("/assets/x.js", public)
    assert not is_public("/v1/models", public) and not is_public("/healthz", public)


def test_middleware():
    app = FastAPI()
    app.get("/health")(lambda: {"ok": 1})
    app.get("/private")(lambda: {"secret": 1})
    app.add_middleware(RequireKey, key="k")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    denied = client.get("/private")
    assert denied.status_code == 401 and denied.json()["error"]["code"] == "invalid_api_key"
    assert client.get("/private", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/private", headers={"Authorization": "Bearer k"}).status_code == 200
    assert client.get("/private", headers={"X-Api-Key": "k"}).status_code == 200

    open_app = FastAPI()
    open_app.get("/private")(lambda: {"secret": 1})
    open_app.add_middleware(RequireKey, key="")
    assert TestClient(open_app).get("/private").status_code == 200
