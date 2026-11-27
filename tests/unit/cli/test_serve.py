"""Tests for chatsaver/cli/serve.py"""

import os

from chatsaver.cli import main


def test_serve_sets_env(monkeypatch):
    calls = {}
    import chatsaver.server.run

    monkeypatch.setattr(chatsaver.server.run, "main", lambda **kw: calls.update(kw) or 0)
    for key in list(os.environ):
        if key.startswith("CHATSAVER_"):
            monkeypatch.delenv(key)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    assert main(["serve", "--backend", "vllm", "--model", "m", "--port", "6000", "--llm-args", "--tp 2"]) == 0
    assert calls["port"] == 6000
    assert os.environ["CHATSAVER_BACKEND"] == "vllm"
    assert os.environ["CHATSAVER_LLM_ARGS"] == "--tp 2"


def test_serve_raw_command(monkeypatch, tmp_path, capsys):
    import chatsaver.server.run

    monkeypatch.setattr(chatsaver.server.run, "main", lambda **kw: 0)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    argv = ["serve", "--llm-command", "vllm serve m --port 8123", "--sessions-dir", str(tmp_path)]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert str(tmp_path) in out and "http://127.0.0.1:8123" in out
    assert os.environ["CHATSAVER_SESSIONS_DIR"] == str(tmp_path)

    assert main(["serve", "--llm-command", "x", "--backend", "vllm"]) == 1
