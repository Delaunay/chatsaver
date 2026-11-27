"""Inspect the session folders (works offline, no server needed)."""

import json
from dataclasses import dataclass

from argklass.command import Command


def list_sessions(root: str) -> list[dict]:
    from chatsaver.store import SessionStore

    return [s.summary() for s in SessionStore(root).list()]


def show_session(root: str, session_id: str) -> dict:
    from chatsaver.store import SessionStore

    session = SessionStore(root).get(session_id)
    return {**session.summary(), "messages": session.history(), "turn_list": [t.summary() for t in session.turns()]}


class Sessions(Command):
    """List sessions, or show one session's conversation and turns."""

    name: str = "sessions"

    @dataclass
    class Arguments:
        sessions_dir: str = ""  # Where chat history is saved (default: same as `chatsaver serve`)
        show: str = ""  # Session id to show in full
        json: bool = False  # Print JSON

    def execute(self, args):
        import os

        from chatsaver.settings import default_sessions_dir

        args.sessions_dir = args.sessions_dir or os.environ.get("CHATSAVER_SESSIONS_DIR") or default_sessions_dir()
        if args.show:
            data = show_session(args.sessions_dir, args.show)
            if args.json:
                print(json.dumps(data, indent=2))
                return 0
            for message in data["messages"]:
                print(f"--- {message['role']}\n{message.get('content', '')}")
            for turn in data["turn_list"]:
                status = turn["status"]
                print(f"turn {turn['turn']}: {status['state']} {status.get('error') or ''}")
            return 0

        sessions = list_sessions(args.sessions_dir)
        if args.json:
            print(json.dumps(sessions, indent=2))
            return 0
        for s in sessions:
            print(f"{s['id']}  turns={s['turns']:<4} last={s['last_state'] or '-':<12} {s.get('title') or ''}")
        return 0


COMMANDS = Sessions
