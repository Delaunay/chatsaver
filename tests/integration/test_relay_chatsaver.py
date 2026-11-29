"""The relay in front of a real chatsaver server, through a link that fails."""

import json

import httpx
from fastapi.testclient import TestClient

from chatsaver.relay.app import create_relay_app
from chatsaver.relay.core import RelaySettings


class FlakyLink(httpx.AsyncBaseTransport):
    """A real HTTP connection that refuses the first ``refuse`` chat calls and cuts the next
    stream after ``cut_after`` lines, like an SSH tunnel going down mid-answer."""

    def __init__(self, refuse=1, cut_after=3):
        self.inner = httpx.AsyncHTTPTransport()
        self.refuse, self.cut_after = refuse, cut_after
        self.chat_calls = 0

    async def handle_async_request(self, request):
        if request.url.path != "/v1/chat/completions":
            return await self.inner.handle_async_request(request)
        self.chat_calls += 1
        if self.chat_calls <= self.refuse:
            raise httpx.ConnectError("tunnel down")
        response = await self.inner.handle_async_request(request)
        if self.chat_calls > self.refuse + 1:
            return response
        cut_after = self.cut_after

        class Cut(httpx.AsyncByteStream):
            async def __aiter__(self):
                lines = 0
                async for piece in response.stream:
                    yield piece
                    lines += piece.count(b"\n\n")
                    if lines >= cut_after:
                        await response.aclose()
                        raise httpx.ReadError("tunnel closed")

        return httpx.Response(response.status_code, headers=response.headers, stream=Cut())


def test_agent_never_sees_the_outage(live_server, fake_llm, tmp_path):
    fake_llm.script = ["hold"]  # the answer is still being generated when the link drops
    fake_llm.release.set()
    link = FlakyLink(refuse=1, cut_after=2)
    settings = RelaySettings(
        upstream=live_server, relay_dir=str(tmp_path / "relay"), retry_interval=0.05, health_interval=0
    )
    with TestClient(create_relay_app(settings, transport=link)) as client:
        client.app.state.relay.retry_backoff = 0
        response = client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True}
        )
        lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        chunks = [json.loads(line) for line in lines[:-1]]
        text = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
        assert text == "echo: hi"
        assert link.chat_calls == 3  # refused, cut, resumed
        assert len(fake_llm.calls) == 1  # generated once on the GPU
