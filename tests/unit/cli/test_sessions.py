"""Tests for chatsaver/cli/sessions.py"""

import json

from chatsaver.cli import main
from chatsaver.store import DONE, SessionStore


def test_sessions_command(tmp_path, capsys):
    store = SessionStore(tmp_path)
    turn = store.create("s1", title="demo").new_turn("r", [{"role": "user", "content": "q"}], {})
    turn.set_response({"message": {"role": "assistant", "content": "a"}})
    turn.set_status(DONE)

    assert main(["sessions", "--sessions-dir", str(tmp_path)]) == 0
    assert "s1" in capsys.readouterr().out

    assert main(["sessions", "--sessions-dir", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["id"] == "s1"

    assert main(["sessions", "--sessions-dir", str(tmp_path), "--show", "s1"]) == 0
    out = capsys.readouterr().out
    assert "q" in out and "turn 1: done" in out

    assert main(["sessions", "--sessions-dir", str(tmp_path), "--show", "s1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["messages"][-1]["content"] == "a"
