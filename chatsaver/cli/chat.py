"""Interactive chat that survives disconnections and can be resumed later."""

from dataclasses import dataclass

from argklass.command import Command


def run_chat(
    url: str,
    session_id: str | None,
    system: str | None,
    model: str | None,
    input_fn=input,
    out=print,
    api_key: str | None = None,
):
    from chatsaver.client import Client, GenerationRestarted

    def on_reconnect(exc, attempt):
        out(f"\n[connection lost ({type(exc).__name__}), reconnecting #{attempt}]", flush=True)

    client = Client(base_url=url, on_reconnect=on_reconnect, api_key=api_key or None)
    session = client.session(session_id or None, system=system or None, model=model or None)
    out(f"[session {session.id}]", flush=True)
    for message in session.messages:
        if message["role"] != "system":
            out(f"{message['role']}> {message.get('content') or ''}", flush=True)

    while True:
        try:
            text = input_fn("you> ")
        except EOFError:
            break
        if text.strip() in ("/quit", "/exit"):
            break
        if not text.strip():
            continue
        out("assistant> ", end="", flush=True)
        try:
            for piece in session.stream(text):
                out(piece, end="", flush=True)
        except GenerationRestarted as exc:
            out(f"\n[generation restarted by the server: {exc}; send your message again]", flush=True)
            continue
        out("", flush=True)
    return session.id


class Chat(Command):
    """Chat with the model through chatsaver; reconnects automatically, resume with --session."""

    name: str = "chat"

    @dataclass
    class Arguments:
        url: str = "http://localhost:8000/v1"  # chatsaver OpenAI-compatible URL
        session: str = ""  # Session id to resume (or create with that id)
        system: str = ""  # System prompt for a new session
        model: str = ""  # Model (default: the first one the server lists)
        api_key: str = ""  # API key (default: $CHATSAVER_API_KEY, then $OPENAI_API_KEY)

    def execute(self, args):
        session_id = run_chat(args.url, args.session, args.system, args.model, api_key=args.api_key)
        print(f"\n[resume with: chatsaver chat --session {session_id}]")
        return 0


COMMANDS = Chat
