"""Tests for chatsaver/cli/relay.py"""

import chatsaver.cli.relay
from chatsaver.cli import main


def test_relay_options(monkeypatch, tmp_path, capsys):
    calls = {}
    monkeypatch.setattr(chatsaver.cli.relay, "run_relay", lambda s, h, p: calls.update(settings=s, host=h, port=p) or 0)
    monkeypatch.setenv("CHATSAVER_UPSTREAM_API_KEY", "from-env")
    monkeypatch.delenv("CHATSAVER_RELAY_API_KEY", raising=False)
    argv = ["relay", "--upstream", "http://localhost:9000/v1", "--relay-dir", str(tmp_path), "--max-wait", "60"]
    assert main(argv) == 0
    settings = calls["settings"]
    assert settings.upstream_url == "http://localhost:9000" and settings.max_wait == 60
    assert settings.upstream_api_key == "from-env" and settings.api_key == ""
    assert calls["host"] == "127.0.0.1" and calls["port"] == 8080

    assert main(["relay", "--host", "0.0.0.0", "--relay-dir", str(tmp_path)]) == 0
    assert "without an API key" in capsys.readouterr().out
