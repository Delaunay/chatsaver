"""Tests for chatsaver/relay/__init__.py"""

import chatsaver.relay


def test_exports():
    assert chatsaver.relay.RelaySettings().upstream_url == "http://localhost:8000"
    assert chatsaver.relay.Relay is not None
