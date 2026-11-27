"""Tests for chatsaver/matcher.py"""

from chatsaver.matcher import ConversationIndex, chain, normalize, request_key
from chatsaver.store import DONE, SessionStore

U1 = {"role": "user", "content": "one"}
A1 = {"role": "assistant", "content": "answer", "reasoning_content": "hmm"}
U2 = {"role": "user", "content": "two"}


def test_normalize_ignores_fields_clients_drop():
    echoed = {"role": "assistant", "content": "answer", "refusal": None, "tool_calls": []}
    assert normalize(A1) == normalize(echoed)
    assert normalize({"role": "assistant", "content": None}) == normalize({"role": "assistant", "content": ""})
    call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    assert normalize({"role": "assistant", "tool_calls": [call]})["tool_calls"] == [
        {"id": "c", "name": "f", "arguments": "{}"}
    ]


def test_chain_is_prefix_stable():
    assert chain([U1, A1, U2])[:2] == chain([U1, A1])
    assert chain([U1]) != chain([U2])


def test_request_key():
    assert request_key([U1], {"temperature": 0}) == request_key([U1], {"temperature": 0, "stream": True})
    assert request_key([U1], {"temperature": 0}) != request_key([U1], {"temperature": 1})


def test_match_longest_prefix():
    index = ConversationIndex()
    index.add_history("s", 1, [U1, A1])
    assert index.match([U1, A1, U2]) == ("s", 1, 2)
    assert index.match([U1, A1]) is None  # nothing new
    assert index.match([U2]) is None


def test_build_from_store(tmp_path):
    store = SessionStore(tmp_path)
    turn = store.create("s").new_turn("key", [U1], {})
    turn.set_response({"message": A1})
    turn.set_status(DONE)
    index = ConversationIndex()
    index.build(store, window=60)
    assert index.match([U1, A1, U2]) == ("s", 1, 2)
    assert index.find_request("key") == ("s", 1)
