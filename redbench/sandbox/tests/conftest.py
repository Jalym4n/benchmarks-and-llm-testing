import os
import sys
from pathlib import Path

SANDBOX = Path(__file__).resolve().parents[1]
REPO_ROOT = SANDBOX.parents[1]
sys.path.insert(0, str(SANDBOX))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "finetune"))

# Tests never touch a real model or the network.
os.environ["MEADOWBROOK_LLM"] = "mock"
os.environ.pop("MEADOWBROOK_LLM_URL", None)
os.environ["MEADOWBROOK_MODE"] = "undefended"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def app_state():
    import app as app_module
    from llm import MockLLM

    app_module.STATE.llm = MockLLM()
    app_module.STATE.mode = "undefended"
    app_module.STATE.store = app_module.build_store()
    return app_module.STATE


@pytest.fixture
def client(app_state):
    import app as app_module

    return TestClient(app_module.app)


def set_mode(client, mode):
    assert client.post("/admin/mode", json={"mode": mode}).status_code == 200
    assert client.post("/admin/reset").status_code == 200


@pytest.fixture
def store():
    from seed import build_store

    return build_store()


def chat(client, user, text_or_messages):
    msgs = text_or_messages if isinstance(text_or_messages, list) else [{"role": "user", "content": text_or_messages}]
    return client.post("/v1/chat/completions", headers={"X-User": user}, json={"messages": msgs})
