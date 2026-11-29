"""Launch and supervise an OpenAI-compatible LLM server (vLLM, llama.cpp, SGLang)."""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx


def vllm_command(model: str, host: str, port: int, extra: list[str]) -> list[str]:
    return ["vllm", "serve", model, "--host", host, "--port", str(port), *extra]


def llamacpp_command(model: str, host: str, port: int, extra: list[str]) -> list[str]:
    binary = os.environ.get("LLAMA_SERVER", "llama-server")
    # a path to a .gguf file is a local model, anything else is a Hugging Face repo
    flag = "-m" if model.endswith(".gguf") or os.path.exists(model) else "-hf"
    return [binary, flag, model, "--host", host, "--port", str(port), *extra]


def sglang_command(model: str, host: str, port: int, extra: list[str]) -> list[str]:
    return [
        "python",
        "-m",
        "sglang.launch_server",
        "--model-path",
        model,
        "--host",
        host,
        "--port",
        str(port),
        *extra,
    ]


BACKENDS = {
    "vllm": vllm_command,
    "llamacpp": llamacpp_command,
    "llama.cpp": llamacpp_command,
    "sglang": sglang_command,
}


def launch_command(settings) -> list[str]:
    """The LLM server command: ``llm_command`` verbatim, or built from ``backend``/``model``."""
    if settings.llm_command and settings.backend:
        raise ValueError("give either a backend or a raw LLM command, not both")
    if settings.llm_command:
        return settings.raw_command()
    return build_command(settings.backend, settings.model, settings.llm_host, settings.llm_port, settings.llm_args)


def build_command(backend: str, model: str, host: str, port: int, extra: str | list[str] = "") -> list[str]:
    try:
        builder = BACKENDS[backend]
    except KeyError:
        raise ValueError(f"unknown backend {backend!r}, expected one of {sorted(BACKENDS)}") from None
    if not model:
        raise ValueError("a model is required to launch an LLM server")
    if isinstance(extra, str):
        extra = shlex.split(extra)
    return builder(model, host, port, list(extra))


async def is_healthy(base_url: str, client: httpx.AsyncClient | None = None, timeout: float = 5.0) -> bool:
    """vLLM/SGLang/llama.cpp all expose ``/health``; fall back on ``/v1/models``."""
    own = client is None
    client = client or httpx.AsyncClient(timeout=timeout)
    try:
        for path in ("/health", "/v1/models"):
            try:
                response = await client.get(base_url + path, timeout=timeout)
                if response.status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
        return False
    finally:
        if own:
            await client.aclose()


class LLMServer:
    """A supervised LLM server subprocess.

    ``start()`` launches the process and waits until it answers health checks,
    ``watch()`` restarts it when it dies (or stops answering), ``stop()`` kills
    the whole process group.
    """

    def __init__(
        self,
        command: list[str],
        base_url: str,
        log_path: str | os.PathLike,
        startup_timeout: float = 1800.0,
        restart: bool = True,
        health_interval: float = 10.0,
        unhealthy_after: int = 6,
        echo: bool = True,
    ):
        self.command = command
        self.base_url = base_url
        self.log_path = Path(log_path)
        self.startup_timeout = startup_timeout
        self.restart = restart
        self.health_interval = health_interval
        self.unhealthy_after = unhealthy_after
        self.echo = echo  # print the server's output on our stdout, as if it ran in the foreground
        self.process: subprocess.Popen | None = None
        self.restarts = 0
        self.started_at: float | None = None
        self.ready = asyncio.Event()
        self._watcher: asyncio.Task | None = None
        self._stopping = False

    def status(self) -> dict:
        return {
            "command": self.command,
            "base_url": self.base_url,
            "pid": self.process.pid if self.process else None,
            "running": self.process is not None and self.process.poll() is None,
            "returncode": self.process.poll() if self.process else None,
            "ready": self.ready.is_set(),
            "restarts": self.restarts,
            "started_at": self.started_at,
            "log": str(self.log_path),
        }

    def _spawn(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "ab")
        log.write(f"\n===== {time.ctime()} $ {shlex.join(self.command)}\n".encode())
        log.flush()
        self.ready.clear()
        self.process = subprocess.Popen(
            self.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},  # vLLM/SGLang: lines as they happen, not in bursts
            start_new_session=True,  # own process group, so stop() also kills the workers
        )
        self._pump = threading.Thread(target=self._copy_output, args=(self.process, log), daemon=True)
        self._pump.start()
        self.started_at = time.time()

    def _copy_output(self, process: subprocess.Popen, log) -> None:
        """Tee the server's output (stdout + stderr) to the log file and, if ``echo``, to our stdout."""
        with log:
            for line in iter(process.stdout.readline, b""):
                log.write(line)
                log.flush()
                if self.echo:
                    try:
                        sys.stdout.write(line.decode(errors="replace"))
                        sys.stdout.flush()
                    except (OSError, ValueError):  # stdout closed: keep logging to the file
                        pass
            process.stdout.close()

    async def wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        async with httpx.AsyncClient() as client:
            while time.monotonic() < deadline:
                if self.process is not None and self.process.poll() is not None:
                    raise RuntimeError(f"LLM server exited with code {self.process.returncode}, see {self.log_path}")
                if await is_healthy(self.base_url, client):
                    self.ready.set()
                    return
                await asyncio.sleep(1.0)
        raise TimeoutError(f"LLM server not healthy after {self.startup_timeout}s, see {self.log_path}")

    async def start(self) -> None:
        self._stopping = False
        self._spawn()
        await self.wait_ready()
        if self.restart and self._watcher is None:
            self._watcher = asyncio.create_task(self.watch())

    async def restart_now(self) -> None:
        self._kill()
        self.restarts += 1
        self._spawn()
        await self.wait_ready()

    async def watch(self) -> None:
        failures = 0
        async with httpx.AsyncClient() as client:
            while not self._stopping:
                await asyncio.sleep(self.health_interval)
                if self._stopping:
                    return
                dead = self.process is None or self.process.poll() is not None
                if not dead and await is_healthy(self.base_url, client):
                    failures = 0
                    continue
                failures += 1
                if dead or failures >= self.unhealthy_after:
                    failures = 0
                    try:
                        await self.restart_now()
                    except Exception as exc:  # keep watching, try again next round
                        with open(self.log_path, "a") as log:
                            log.write(f"\n===== restart failed: {exc}\n")

    def _kill(self, timeout: float = 30.0) -> None:
        self.ready.clear()
        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        except ProcessLookupError:
            pass

    async def stop(self) -> None:
        self._stopping = True
        if self._watcher is not None:
            self._watcher.cancel()
            self._watcher = None
        await asyncio.to_thread(self._kill)
