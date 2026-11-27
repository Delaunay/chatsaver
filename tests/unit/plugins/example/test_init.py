"""Tests for chatsaver/plugins/example/__init__.py"""

from chatsaver.cli import main


def test_hello(capsys):
    assert main(["hello", "--who", "tests"]) == 0
    assert capsys.readouterr().out.strip() == "Hello, tests!"
