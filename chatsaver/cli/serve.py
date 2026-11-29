"""Start the chatsaver server, optionally launching the LLM server it wraps."""

import os
from dataclasses import dataclass

from argklass.command import Command


class Serve(Command):
    """Start the session wrapper (and the LLM server when --backend is given).

    chatsaver listens on :8000 like vLLM would and moves the LLM server to :8001, so
    OpenAI clients keep using http://<host>:8000/v1 unchanged.

    Examples:
      chatsaver serve --backend vllm --model Qwen/Qwen3-8B --llm-args "--max-model-len 32768"
      chatsaver serve --backend llamacpp --model ./model.gguf
      chatsaver serve --llm-command "vllm serve Qwen/Qwen3-8B --port 8001 --tensor-parallel-size 2"
      chatsaver serve --llm-command "llama-server -m {model} --port {port} -ngl 99" --model ./m.gguf
      chatsaver serve --upstream http://gpu-node:8001 --sessions-dir /scratch/me/chats
      CHATSAVER_API_KEY=secret chatsaver serve --backend llamacpp --model ./m.gguf   # clients need the key
    """

    name: str = "serve"

    @dataclass
    class Arguments:
        host: str = "0.0.0.0"  # Interface to bind
        port: int = 8000  # Port to listen on (where clients expect the OpenAI API)
        reload: bool = False  # Restart the server when the code changes (restarts the LLM too)
        sessions_dir: str = ""  # Where chat history is saved (default: ~/.local/share/chatsaver/sessions)
        backend: str = ""  # LLM server to launch: vllm | llamacpp | sglang (empty: use --upstream)
        model: str = ""  # Model to serve (HF id or .gguf path) / default model for requests
        upstream: str = ""  # URL of an already running LLM server (default: the launched one)
        llm_host: str = "127.0.0.1"  # Interface the launched LLM server binds to
        llm_port: int = 8001  # Port of the launched LLM server
        llm_args: str = ""  # Extra arguments for the LLM server, e.g. "--tensor-parallel-size 2"
        llm_command: str = ""  # Full LLM server command, run as is ({host} {port} {model} are filled in)
        llm_log: str = ""  # LLM server log (default: <sessions-dir>/llm-server.log)
        quiet_llm: bool = False  # Do not print the LLM server's output (it is still saved to --llm-log)
        stall_timeout: float = 600.0  # Abort and retry a turn when no token arrives for that long
        max_retries: int = 2  # Automatic retries of a failed/stalled turn
        dedup_window: float = 600.0  # Identical requests within that many seconds reattach (0: off)
        resume_interrupted: bool = False  # Restart turns interrupted by a previous crash at startup
        api_key: str = ""  # Key clients must send (default: $CHATSAVER_API_KEY; empty: no authentication)
        upstream_api_key: str = (
            ""  # Key for the LLM server (default: $CHATSAVER_UPSTREAM_API_KEY, or --api-key in the LLM command)
        )

    def execute(self, args):
        from chatsaver.server.run import main
        from chatsaver.settings import Settings, default_sessions_dir

        settings = Settings(
            sessions_dir=args.sessions_dir or os.environ.get("CHATSAVER_SESSIONS_DIR") or default_sessions_dir(),
            upstream=args.upstream,
            model=args.model,
            backend=args.backend,
            llm_host=args.llm_host,
            llm_port=args.llm_port,
            llm_args=args.llm_args,
            llm_command=args.llm_command,
            llm_echo=not args.quiet_llm,
            llm_log=args.llm_log,
            stall_timeout=args.stall_timeout,
            max_retries=args.max_retries,
            dedup_window=args.dedup_window,
            resume_interrupted=args.resume_interrupted,
            # prefer the environment for secrets: command lines are visible to every user in `ps`
            api_key=args.api_key or os.environ.get("CHATSAVER_API_KEY", ""),
            upstream_api_key=args.upstream_api_key or os.environ.get("CHATSAVER_UPSTREAM_API_KEY", ""),
        )
        if settings.llm_command and settings.backend:
            print("error: give either --backend or --llm-command, not both")
            return 1
        settings.to_env()
        print(f"chat history: {settings.sessions_dir}", flush=True)
        if settings.launches_llm:
            print(f"LLM server: {settings.upstream_url}", flush=True)
        print(f"authentication: {'API key required' if settings.api_key else 'none (open to anyone who can connect)'}")
        if not settings.api_key and args.host not in ("127.0.0.1", "localhost", "::1"):
            print(
                f"warning: listening on {args.host} without an API key, set CHATSAVER_API_KEY or use --host 127.0.0.1"
            )

        return main(host=args.host, port=args.port, reload=args.reload)


COMMANDS = Serve
