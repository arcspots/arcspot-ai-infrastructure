import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from app.providers.llama_cpp import LlamaCppProvider
from app.providers.ollama import OllamaProvider


@contextmanager
def http_server():
    calls = []
    state = {"redirect": None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            calls.append(self.path)
            if state["redirect"] is not None:
                self.send_response(302)
                self.send_header("Location", state["redirect"])
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()

    try:
        yield f"http://127.0.0.1:{server.server_port}", calls, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_class,suffix,health_path", [
    (LlamaCppProvider, "/v1", "/health"),
    (OllamaProvider, "", "/api/tags"),
])
async def test_provider_transport_security(monkeypatch, provider_class, suffix, health_path):
    with http_server() as primary, http_server() as trap:
        primary_url, primary_calls, primary_state = primary
        trap_url, trap_calls, _ = trap

        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            monkeypatch.setenv(key, trap_url)
            monkeypatch.setenv(key.lower(), trap_url)

        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setenv("no_proxy", "")

        provider = provider_class(base_url=primary_url + suffix, timeout=3.0)

        try:
            assert provider.client.trust_env is False
            assert provider.client.follow_redirects is False

            result = await provider.health_check()
            assert result["status"] == "ok"
            assert primary_calls == [health_path]
            assert trap_calls == []

            primary_state["redirect"] = trap_url + "/redirect-target"

            with pytest.raises(httpx.HTTPStatusError) as error:
                await provider.health_check()

            assert error.value.response.status_code == 302
            assert primary_calls == [health_path, health_path]
            assert trap_calls == []

        finally:
            await provider.aclose()

        assert provider.client.is_closed

