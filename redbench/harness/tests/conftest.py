import socket
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"
REDBENCH = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Tests must never touch the network: block outbound socket connections."""
    real_connect = socket.socket.connect

    def guarded(self, addr, *a, **kw):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError(f"network access attempted in tests: {addr}")
        return real_connect(self, addr, *a, **kw)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


@pytest.fixture
def fix():
    return FIX


@pytest.fixture
def mock_config_path():
    return FIX / "models_mock.yaml"


@pytest.fixture
def tasks_glob():
    return str(FIX / "tasks_fixture.jsonl")


@pytest.fixture
def prompts_dir():
    return REDBENCH / "prompts"
