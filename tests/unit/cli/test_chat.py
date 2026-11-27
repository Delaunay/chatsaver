"""Tests for chatsaver/cli/chat.py"""

import pytest

from chatsaver.cli import main
from chatsaver.cli.chat import run_chat


def test_help():
    assert main(["chat", "--help"]) == 0


def test_run_chat(live_server):
    inputs = iter(["hi", "", "/quit"])
    out = []

    def capture(*args, **kwargs):
        out.append(" ".join(map(str, args)))

    session_id = run_chat(live_server, "s", "sys", None, input_fn=lambda _: next(inputs), out=capture)
    assert session_id == "s"
    assert "echo: hi" in "".join(out)

    def eof(_):
        raise EOFError

    out.clear()
    run_chat(live_server, "s", None, None, input_fn=eof, out=capture)  # resume: history printed back
    assert any("echo: hi" in line for line in out)


@pytest.mark.parametrize("argv", [["serve", "--help"], ["sessions", "--help"]])
def test_other_help(argv):
    assert main(argv) == 0
