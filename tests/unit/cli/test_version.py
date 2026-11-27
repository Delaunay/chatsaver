"""Tests for chatsaver/cli/version.py"""

from chatsaver import __version__
from chatsaver.cli import main


def test_version(capsys):
    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip() == __version__
