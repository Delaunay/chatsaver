"""Tests for chatsaver/cli/__init__.py"""

from chatsaver.cli import discover_commands, main


def test_discover_commands():
    assert {"serve", "version", "db", "hello"} <= set(discover_commands())


def test_help():
    assert main(["--help"]) == 0


def test_no_command():
    assert main([]) == 0
