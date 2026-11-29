"""Runtime configuration, read from ``CHATSAVER_*`` environment variables.

The CLI (``chatsaver serve``) writes its options to the environment before starting
uvicorn, so the settings survive ``--reload`` and the ASGI factory can read them.
"""

from __future__ import annotations

import os
import shlex
from dataclasses import dataclass, field, fields
from pathlib import Path

PREFIX = "CHATSAVER_"


def default_sessions_dir() -> str:
    """A fixed location, so a restart from another directory finds the same history."""
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return str(Path(data_home) / "chatsaver" / "sessions")


def command_option(argv: list[str], name: str) -> str | None:
    """Value of ``name`` (``--name value`` or ``--name=value``) in a command line, last one wins."""
    found = None
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            found = argv[i + 1]
        elif arg.startswith(name + "="):
            found = arg.split("=", 1)[1]
    return found


def command_address(argv: list[str]) -> tuple[str | None, int | None]:
    """``--host`` / ``--port`` given in an LLM server command line (vLLM, SGLang, llama.cpp)."""
    port = command_option(argv, "--port")
    return command_option(argv, "--host"), int(port) if port and port.isdigit() else None


@dataclass
class Settings:
    sessions_dir: str = field(default_factory=default_sessions_dir)  # Root folder, one sub-folder per session
    upstream: str = ""  # Base URL of the LLM server (default: http://<llm_host>:<llm_port>)
    model: str = ""  # Model to serve / default model for requests
    backend: str = ""  # vllm | llamacpp | sglang | "" (do not launch, use `upstream`)
    llm_host: str = "127.0.0.1"  # Interface the launched LLM server binds to
    llm_port: int = 8001  # Port of the launched LLM server
    llm_args: str = ""  # Extra arguments for the LLM server (shell-quoted)
    llm_command: str = ""  # Full LLM server command, used verbatim ({host} {port} {model} are substituted)
    llm_log: str = ""  # LLM server log file (default: <sessions_dir>/llm-server.log)
    llm_startup_timeout: float = 1800.0  # Seconds to wait for the LLM server to be healthy
    llm_restart: bool = True  # Restart the LLM server when it dies
    llm_echo: bool = True  # Print the LLM server's output on chatsaver's stdout (always saved to llm_log)
    stall_timeout: float = 600.0  # Abort a turn when no token arrives for that many seconds
    max_retries: int = 2  # Automatic retries of a turn that failed or stalled
    dedup_window: float = 600.0  # Identical OpenAI requests within that many seconds reattach (0: off)
    resume_interrupted: bool = False  # Restart turns interrupted by a wrapper crash on startup
    api_key: str = ""  # Key clients must send (Authorization: Bearer <key>); empty: no authentication
    upstream_api_key: str = ""  # Key sent to the LLM server (default: the --api-key of the launched command)

    @property
    def launches_llm(self) -> bool:
        return bool(self.backend or self.llm_command)

    def raw_command(self) -> list[str]:
        """``llm_command`` with its placeholders filled in."""
        command = self.llm_command
        for key, value in (("{host}", self.llm_host), ("{port}", str(self.llm_port)), ("{model}", self.model)):
            command = command.replace(key, value)
        return shlex.split(command)

    @property
    def upstream_url(self) -> str:
        if self.upstream:
            return self.upstream.rstrip("/")
        host, port = self.llm_host, self.llm_port
        if self.llm_command:
            cmd_host, cmd_port = command_address(self.raw_command())
            host = cmd_host or host
            port = cmd_port or port
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        return f"http://{host}:{port}"

    @property
    def upstream_key(self) -> str:
        """Key chatsaver sends to the LLM server: explicit, or read from the command it launches."""
        if self.upstream_api_key:
            return self.upstream_api_key
        if self.llm_command:
            argv = self.raw_command()
        elif self.backend:
            argv = shlex.split(self.llm_args)
        else:
            return ""
        return command_option(argv, "--api-key") or ""

    @classmethod
    def from_env(cls, environ=None) -> Settings:
        environ = os.environ if environ is None else environ
        values = {}
        for f in fields(cls):
            raw = environ.get(PREFIX + f.name.upper())
            if raw is None:
                continue
            if f.type in ("bool", bool):
                values[f.name] = raw.lower() in ("1", "true", "yes", "on")
            elif f.type in ("int", int):
                values[f.name] = int(raw)
            elif f.type in ("float", float):
                values[f.name] = float(raw)
            else:
                values[f.name] = raw
        return cls(**values)

    def to_env(self, environ=None) -> None:
        environ = os.environ if environ is None else environ
        for f in fields(self):
            environ[PREFIX + f.name.upper()] = str(getattr(self, f.name))
