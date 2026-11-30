"""
AUDIT_SURFACES S-3, S-4, S-16: what a web page or an unauthenticated client can make the
loopback server do.

What it tests:   Host check (DNS rebinding) and --allowed-hosts, cross-origin state-changing
                 requests refused, same-origin web UI requests served, /admin/* Content-Type,
                 /admin/lora/load confined to --lora-dir (real binary), the API key checked
                 before the rate limit (real binary).
What it does NOT test: a browser, a real DNS rebind, the in-flight gate (a model-less server
                 holds no request long enough to fill it).
"""

import os
import socket
import subprocess
import sys
import time

import httpx
import pytest

import conftest

EVIL = "https://evil.example"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _server_cmd(port: int, *extra: str) -> list[str]:
    if conftest.SERVER_BIN:
        return [conftest.SERVER_BIN, "--host", "127.0.0.1", "--port", str(port), *extra]
    return [sys.executable, "-m", "mock_server", "--port", str(port), *extra]


@pytest.fixture
def server(request):
    """Start a server with request.param as extra args, yield (base URL, port)."""
    port = _free_port()
    proc = subprocess.Popen(_server_cmd(port, *request.param), cwd=os.path.dirname(__file__),
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30
    try:
        while True:
            if proc.poll() is not None:
                pytest.fail(f"server exited {proc.returncode}: {proc.stderr.read().decode()[-500:]}")
            try:
                if httpx.get(base + "/health", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if time.monotonic() > deadline:
                pytest.fail("server did not answer /health within 30 s")
            time.sleep(0.1)
        yield base, port
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _err(r: httpx.Response) -> dict:
    body = r.json()
    assert "error" in body, r.text
    return body["error"]


@pytest.mark.nomodel
class TestHostAndOrigin:

    @pytest.mark.parametrize("server", [()], indirect=True)
    def test_foreign_host_is_refused(self, server):
        base, port = server
        for host in ("evil.example", f"evil.example:{port}", f"127.0.0.1.evil.example:{port}"):
            r = httpx.get(base + "/v1/models", headers={"Host": host}, timeout=5)
            assert r.status_code == 403, (host, r.text)
            assert "--allowed-hosts" in _err(r)["message"]
        r = httpx.post(base + "/admin/resume", headers={"Host": "evil.example"}, timeout=5)
        assert r.status_code == 403, r.text

    @pytest.mark.parametrize("server", [()], indirect=True)
    def test_loopback_hosts_pass(self, server):
        base, port = server
        for host in (f"127.0.0.1:{port}", f"localhost:{port}", "localhost", f"[::1]:{port}"):
            r = httpx.get(base + "/v1/models", headers={"Host": host}, timeout=5)
            assert r.status_code == 200, (host, r.text)

    @pytest.mark.parametrize("server", [("--allowed-hosts", "imp.example")], indirect=True)
    def test_allowed_hosts_adds_a_name(self, server):
        base, _ = server
        assert httpx.get(base + "/v1/models", headers={"Host": "imp.example"}, timeout=5).status_code == 200
        assert httpx.get(base + "/v1/models", headers={"Host": "evil.example"}, timeout=5).status_code == 403

    @pytest.mark.parametrize("server", [()], indirect=True)
    def test_cross_origin_post_is_refused(self, server):
        base, _ = server
        # The audit's page script: fetch(".../admin/suspend", {method: "POST", mode: "no-cors"}).
        for path in ("/admin/suspend", "/admin/resume", "/v1/chat/completions"):
            r = httpx.post(base + path, headers={"Origin": EVIL}, timeout=5)
            assert r.status_code == 403, (path, r.text)
            assert "--cors-origins" in _err(r)["message"]
        r = httpx.post(base + "/admin/resume", headers={"Origin": "null"}, timeout=5)
        assert r.status_code == 403, r.text

    @pytest.mark.parametrize("server", [()], indirect=True)
    def test_same_origin_web_ui_is_served(self, server):
        base, _ = server
        if conftest.SERVER_BIN:  # the mock serves no page
            page = httpx.get(base + "/", headers={"Origin": base}, timeout=5)
            assert page.status_code == 200, page.text
        r =httpx.post(base + "/admin/resume", headers={"Origin": base}, timeout=5)
        assert r.status_code == 200, r.text
        # No Origin at all (curl, SDKs, Open WebUI's backend) is not a browser page.
        assert httpx.post(base + "/admin/resume", timeout=5).status_code == 200

    @pytest.mark.parametrize("server", [("--cors-origins", EVIL)], indirect=True)
    def test_listed_origin_may_post(self, server):
        base, _ = server
        r = httpx.post(base + "/admin/resume", headers={"Origin": EVIL}, timeout=5)
        assert r.status_code == 200, r.text

    @pytest.mark.parametrize("server", [()], indirect=True)
    def test_admin_refuses_form_and_text_bodies(self, server):
        base, _ = server
        for ct in ("text/plain;charset=UTF-8", "application/x-www-form-urlencoded"):
            r = httpx.post(base + "/admin/lora/load", headers={"Content-Type": ct},
                           content=b'{"path": "/models/x.safetensors"}', timeout=5)
            assert r.status_code == 415, (ct, r.text)
            assert "application/json" in _err(r)["message"]


@pytest.mark.nomodel
class TestServerOnlyGuards:
    """--lora-dir and auth ordering live in the binary; the mock has neither."""

    @pytest.fixture(autouse=True)
    def _real_only(self):
        if not conftest.SERVER_BIN:
            pytest.skip("real binary lane only")

    @pytest.mark.parametrize("server", [("--lora-dir", "/tmp/imp-trust-loras")], indirect=True)
    def test_lora_path_outside_dir_is_400(self, server):
        base, _ = server
        for path in ("/etc/passwd", "/tmp/imp-trust-loras/../x.safetensors", "../x"):
            r = httpx.post(base + "/admin/lora/load", json={"path": path}, timeout=5)
            assert r.status_code == 400, (path, r.text)
            assert _err(r).get("code") == "lora_path_refused", r.text

    @pytest.mark.parametrize("server", [()], indirect=True)
    def test_lora_load_refused_without_a_dir(self, server):
        base, _ = server
        r = httpx.post(base + "/admin/lora/load", json={"path": "/tmp/adapter"}, timeout=5)
        assert r.status_code == 400, r.text
        assert _err(r).get("code") == "lora_path_refused", r.text

    @pytest.mark.parametrize("server", [("--api-key", "k", "--rate-limit", "2")], indirect=True)
    def test_wrong_key_is_401_never_429(self, server):
        base, _ = server
        good = {"Authorization": "Bearer k"}
        bad = {"Authorization": "Bearer nope"}
        codes = [httpx.post(base + "/admin/lora/unload", json={"id": 1}, headers=bad, timeout=5).status_code
                 for _ in range(5)]
        assert codes == [401] * 5, codes
        # Unauthenticated requests took no budget: both authenticated ones are admitted.
        ok = [httpx.post(base + "/admin/lora/unload", json={"id": 1}, headers=good, timeout=5).status_code
              for _ in range(2)]
        assert ok == [404, 404], ok
        # The server is now full; a wrong key still learns only 401.
        r = httpx.post(base + "/admin/lora/unload", json={"id": 1}, headers=bad, timeout=5)
        assert r.status_code == 401, r.text
        assert httpx.post(base + "/admin/lora/unload", json={"id": 1}, headers=good,
                          timeout=5).status_code == 429
