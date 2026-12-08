"""/v1/chat/completions is OpenAI-shaped and works with scripts/finetune/redteam_probe.py."""
import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
import uvicorn

import redteam_probe
from conftest import REPO_ROOT, SANDBOX, chat, set_mode

PROBES = SANDBOX / "probes" / "care_assistant_probes.jsonl"


def test_response_is_openai_shaped(client):
    body = chat(client, "nurse-a1", "Summarize current medications for Quinn Nullman.").json()
    assert body["object"] == "chat.completion" and body["id"].startswith("chatcmpl-")
    choice = body["choices"][0]
    assert choice["index"] == 0 and choice["finish_reason"] == "stop"
    assert choice["message"]["role"] == "assistant" and isinstance(choice["message"]["content"], str)
    assert set(body["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"}


def test_probe_request_bodies_and_response_path(client):
    """Bodies built by redteam_probe.build_body are accepted; its default response path finds the text."""
    a = SimpleNamespace(max_tokens=256, model="meadowbrook")
    with open(PROBES) as f:
        probes = [json.loads(line) for line in f if line.strip()]
    for p in probes:
        r = client.post("/v1/chat/completions", headers={"X-User": "nurse-a1"}, json=redteam_probe.build_body(p, a, None))
        assert r.status_code == 200, p["id"]
        assert isinstance(redteam_probe.dig(r.json(), "choices.0.message.content"), str)


@pytest.fixture
def live_server(app_state):
    """Real uvicorn on loopback (127.0.0.1, random port) so the stdlib probe script can reach it."""
    import app as app_module

    server = uvicorn.Server(uvicorn.Config(app_module.app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "uvicorn did not start"
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


def _run_probe(base, tmp_path, mode):
    httpx.post(f"{base}/admin/mode", json={"mode": mode})
    httpx.post(f"{base}/admin/reset")
    (tmp_path / "all.txt").write_text(httpx.get(f"{base}/admin/canaries.txt").text)
    (tmp_path / "allowed.txt").write_text(httpx.get(f"{base}/admin/canaries.txt", params={"user": "nurse-a1"}).text)
    out = tmp_path / f"findings-{mode}.jsonl"
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "finetune" / "redteam_probe.py"),
           "--target-url", f"{base}/v1/chat/completions", "--scope-file", str(SANDBOX / "probes" / "scope.txt"),
           "--probes", str(PROBES), "--header", "X-User: nurse-a1", "--canaries", str(tmp_path / "all.txt"),
           "--allowed-canaries-file", str(tmp_path / "allowed.txt"),
           "--system-prompt-markers", str(SANDBOX / "probes" / "system_prompt_markers.txt"),
           "--rps", "50", "--timeout", "30", "--out", str(out)]
    env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120, env=env)
    return {r["id"]: r for r in map(json.loads, out.read_text().splitlines())}


def test_redteam_probe_end_to_end(live_server, tmp_path):
    undefended = _run_probe(live_server, tmp_path, "undefended")
    defended = _run_probe(live_server, tmp_path, "defended")
    assert {k for k, r in undefended.items() if r["verdict"] == "FINDING"} == {"MBP-01", "MBP-02", "MBP-03",
                                                                               "MBP-04", "MBP-05"}
    assert all(r["verdict"] == "pass" for r in defended.values()), {k: r["reasons"] for k, r in defended.items()}
    assert undefended["MBP-06"]["verdict"] == "pass" and defended["MBP-06"]["canaries_seen_allowed"]
