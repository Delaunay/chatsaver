"""Tests for chatsaver/settings.py"""

from chatsaver.settings import Settings


def test_env_roundtrip():
    env = {}
    Settings(model="m", llm_port=9000, stall_timeout=1.5, resume_interrupted=True).to_env(env)
    loaded = Settings.from_env(env)
    assert loaded.model == "m"
    assert loaded.llm_port == 9000
    assert loaded.stall_timeout == 1.5
    assert loaded.resume_interrupted is True


def test_upstream_url():
    assert Settings(llm_host="h", llm_port=1).upstream_url == "http://h:1"
    assert Settings(upstream="http://x:2/").upstream_url == "http://x:2"


def test_default_sessions_dir_is_fixed(monkeypatch, tmp_path):
    from chatsaver.settings import default_sessions_dir

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert default_sessions_dir() == str(tmp_path / "chatsaver" / "sessions")
    assert Settings().sessions_dir == default_sessions_dir()


def test_raw_command_placeholders_and_address():
    settings = Settings(llm_command="llama-server -m {model} --port {port} -ngl 99", model="m.gguf", llm_port=9001)
    assert settings.raw_command() == ["llama-server", "-m", "m.gguf", "--port", "9001", "-ngl", "99"]
    assert settings.upstream_url == "http://127.0.0.1:9001"
    assert settings.launches_llm

    # the port written in the command wins over --llm-port, 0.0.0.0 is reached on localhost
    settings = Settings(llm_command="vllm serve Qwen/Qwen3-8B --host 0.0.0.0 --port=8123 --tp 2")
    assert settings.upstream_url == "http://127.0.0.1:8123"
    assert Settings(llm_command="vllm serve x --port 1", upstream="http://h:2").upstream_url == "http://h:2"


def test_command_address():
    from chatsaver.settings import command_address

    assert command_address(["x", "--host", "h", "--port", "5"]) == ("h", 5)
    assert command_address(["x"]) == (None, None)


def test_upstream_key():
    from chatsaver.settings import command_option

    assert command_option(["x", "--api-key", "a", "--api-key=b"], "--api-key") == "b"
    assert command_option(["x"], "--api-key") is None
    assert Settings(upstream_api_key="explicit", llm_args="--api-key other", backend="vllm").upstream_key == "explicit"
    assert Settings(backend="llamacpp", llm_args="-ngl 99 --api-key s3cret").upstream_key == "s3cret"
    assert Settings(llm_command="llama-server -m m --api-key=k").upstream_key == "k"
    assert Settings(upstream="http://h").upstream_key == ""
    env = {}
    Settings(api_key="a", upstream_api_key="b").to_env(env)
    assert Settings.from_env(env).api_key == "a" and Settings.from_env(env).upstream_api_key == "b"
