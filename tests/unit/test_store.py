"""Tests for chatsaver/store.py"""

import pytest

from chatsaver.store import DONE, INTERRUPTED, RUNNING, NotFound, SessionStore, StoreError, read_jsonl


def test_create_and_get(tmp_path):
    store = SessionStore(tmp_path)
    session = store.create("abc", model="m", system="be nice")
    assert (tmp_path / "abc" / "session.json").is_file()
    again = store.get("abc")
    assert again.meta["model"] == "m"
    assert again.history() == [{"role": "system", "content": "be nice"}]
    with pytest.raises(StoreError):
        store.create("abc")
    assert store.get_or_create("abc").id == session.id


@pytest.mark.parametrize("bad", ["../x", "a/b", ".hidden", "x" * 200])
def test_rejects_unsafe_ids(tmp_path, bad):
    with pytest.raises(StoreError):
        SessionStore(tmp_path).create(bad)


def test_missing_session(tmp_path):
    with pytest.raises(NotFound):
        SessionStore(tmp_path).get("nope")


def test_turns_and_history(tmp_path):
    session = SessionStore(tmp_path).create("s")
    prompt = [{"role": "user", "content": "hi"}]
    turn = session.new_turn("r1", prompt, {"temperature": 0})
    assert turn.index == 1 and turn.id == "000001"
    assert session.find_request("r1").index == 1
    assert session.history() == []  # not completed yet

    turn.set_response({"message": {"role": "assistant", "content": "hello"}})
    turn.set_status(DONE)
    assert session.history() == prompt + [{"role": "assistant", "content": "hello"}]
    assert session.new_turn("r2", [], {}).index == 2
    assert session.summary()["turns"] == 2


def test_recover_marks_inflight_turns(tmp_path):
    store = SessionStore(tmp_path)
    turn = store.create("s").new_turn("r", [], {})
    turn.set_status(RUNNING)
    assert [t.index for t in store.recover()] == [1]
    assert turn.state == INTERRUPTED


def test_read_jsonl_skips_partial_line(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n{"a": ')
    assert read_jsonl(path) == [{"a": 1}, {"a": 2}]
    assert read_jsonl(path, offset=1) == [{"a": 2}]
    assert read_jsonl(tmp_path / "missing") == []
