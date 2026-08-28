"""
Shared pytest fixtures.

Two guarantees this file provides for the whole suite:

1. Tests never touch the real `cache_data/` tree.
2. Any test not marked `integration` that attempts a network call fails loudly
   rather than silently hitting a live API. Without this, an "offline" test can
   quietly become a network test the first time someone adds a call, and the
   suite starts depending on the weather.
"""
import socket
import sys
from pathlib import Path

import pytest

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

# The agents import dotenv at module scope; stub it so the suite runs without it.
try:  # pragma: no cover - trivial
    import dotenv  # noqa: F401
except ImportError:  # pragma: no cover
    import types
    _stub = types.ModuleType("dotenv")
    _stub.load_dotenv = lambda *a, **k: None
    sys.modules["dotenv"] = _stub


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: hits live external APIs; run with -m integration")
    config.addinivalue_line("markers", "drkg: requires data/drkg.tsv (~384MB) and entity_maps.json")


@pytest.fixture(autouse=True)
def _no_network(request, monkeypatch):
    """Fail any unmarked test that opens a socket."""
    if request.node.get_closest_marker("integration"):
        return

    class _Blocked(socket.socket):
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "Network access attempted in a non-integration test. "
                "Mock the call, or mark the test with @pytest.mark.integration."
            )

    monkeypatch.setattr(socket, "socket", _Blocked)


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    """Point the file cache at a temp dir so tests never write to cache_data/."""
    monkeypatch.setenv("DRUG_CACHE_DIR", str(tmp_path / "cache"))
