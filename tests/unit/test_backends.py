"""Tests for chatsaver/backends.py"""

import asyncio
import socket
import sys

import pytest

from chatsaver.backends import LLMServer, build_command, is_healthy


def test_build_command():
    assert build_command("vllm", "Qwen/Qwen3-8B", "127.0.0.1", 8000, "--tp 2") == [
        "vllm", "serve", "Qwen/Qwen3-8B", "--host", "127.0.0.1", "--port", "8000", "--tp", "2",
    ]  # fmt: skip
    assert build_command("llamacpp", "m.gguf", "h", 1)[1:3] == ["-m", "m.gguf"]
    assert build_command("llamacpp", "org/repo-GGUF", "h", 1)[1:3] == ["-hf", "org/repo-GGUF"]
    assert "sglang.launch_server" in build_command("sglang", "m", "h", 1)
    with pytest.raises(ValueError):
        build_command("nope", "m", "h", 1)
    with pytest.raises(ValueError):
        build_command("vllm", "", "h", 1)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_llm_server_lifecycle(tmp_path):
    # stand-in LLM server: a static file server where GET /health returns 200
    (tmp_path / "health").write_text("ok")
    port = free_port()
    command = [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "-d", str(tmp_path)]
    server = LLMServer(command, f"http://127.0.0.1:{port}", tmp_path / "llm.log", startup_timeout=20)
    await server.start()
    try:
        assert server.ready.is_set()
        assert server.status()["running"]
        assert await is_healthy(server.base_url)

        await server.restart_now()
        assert server.restarts == 1 and server.ready.is_set()
    finally:
        await server.stop()
    assert server.process is None
    assert "http.server" in (tmp_path / "llm.log").read_text()


async def test_llm_server_exits_early(tmp_path):
    server = LLMServer([sys.executable, "-c", "raise SystemExit(3)"], "http://127.0.0.1:9", tmp_path / "l.log")
    with pytest.raises(RuntimeError, match="code 3"):
        await asyncio.wait_for(server.start(), 20)
    await server.stop()


def test_launch_command():
    from chatsaver.backends import launch_command
    from chatsaver.settings import Settings

    assert launch_command(Settings(llm_command="sglang-custom --port {port}", llm_port=7)) == [
        "sglang-custom", "--port", "7",
    ]  # fmt: skip
    assert launch_command(Settings(backend="vllm", model="m"))[:3] == ["vllm", "serve", "m"]
    with pytest.raises(ValueError):
        launch_command(Settings(backend="vllm", model="m", llm_command="x"))
