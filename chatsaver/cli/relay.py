"""Run the relay next to the agent (laptop), in front of chatsaver reached through a tunnel."""

import os
from dataclasses import dataclass

from argklass.command import Command


def run_relay(settings, host: str, port: int) -> int:
    import uvicorn

    from chatsaver.relay.app import create_relay_app

    print(f"relay: http://{'localhost' if host in ('0.0.0.0', '127.0.0.1') else host}:{port}/v1", flush=True)
    print(f"   UI: http://localhost:{port}/", flush=True)
    print(f"  -> chatsaver: {settings.upstream_url}", flush=True)
    print(f"journal: {settings.relay_dir}", flush=True)
    print(f"authentication: {'API key required' if settings.api_key else 'none'}", flush=True)
    try:
        uvicorn.run(create_relay_app(settings), host=host, port=port, timeout_keep_alive=75)
    except KeyboardInterrupt:
        pass
    return 0


class Relay(Command):
    """Keep agent requests alive while the link to chatsaver is down (SSH tunnel, MFA re-login...).

    Point the agent at the relay instead of the tunnel; open the URL in a browser for the
    chat, request history and connection monitor.

    Examples:
      ssh -N -L 8000:localhost:8000 mila-compute &         # tunnel to `chatsaver serve` on the node
      chatsaver relay --upstream http://localhost:8000     # agent: OPENAI_API_BASE=http://localhost:8080/v1
      CHATSAVER_UPSTREAM_API_KEY=secret chatsaver relay    # chatsaver started with CHATSAVER_API_KEY=secret
    """

    name: str = "relay"

    @dataclass
    class Arguments:
        upstream: str = "http://localhost:8000"  # chatsaver's URL from here (the local end of the tunnel)
        host: str = "127.0.0.1"  # Interface to bind (keep it local unless you set an --api-key)
        port: int = 8080  # Port the agent connects to
        relay_dir: str = ""  # Journal of requests and connection events (default: ~/.local/share/chatsaver/relay)
        api_key: str = ""  # Key agents must send to the relay (default: $CHATSAVER_RELAY_API_KEY; empty: none)
        upstream_api_key: str = ""  # Key for chatsaver (default: $CHATSAVER_UPSTREAM_API_KEY; empty: the agent's)
        max_wait: float = 86400.0  # Seconds a request keeps retrying while chatsaver is unreachable
        max_failures: int = 3  # Generation failures reported by chatsaver before a request fails
        read_timeout: float = 60.0  # Reconnect when chatsaver sends nothing (not even a keepalive) for that long
        retry_interval: float = 5.0  # Longest wait between two reconnection attempts
        dedup_window: float = 600.0  # Identical requests within that many seconds reattach (0: off)

    def execute(self, args):
        from chatsaver.relay.core import RelaySettings, default_relay_dir

        settings = RelaySettings(
            upstream=args.upstream,
            relay_dir=args.relay_dir or default_relay_dir(),
            api_key=args.api_key or os.environ.get("CHATSAVER_RELAY_API_KEY", ""),
            upstream_api_key=args.upstream_api_key or os.environ.get("CHATSAVER_UPSTREAM_API_KEY", ""),
            max_wait=args.max_wait,
            max_failures=args.max_failures,
            read_timeout=args.read_timeout,
            retry_interval=args.retry_interval,
            dedup_window=args.dedup_window,
        )
        if not settings.api_key and args.host not in ("127.0.0.1", "localhost", "::1"):
            print(f"warning: relay listening on {args.host} without an API key")
        return run_relay(settings, args.host, args.port)


COMMANDS = Relay
