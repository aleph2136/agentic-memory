"""
Shared pytest fixtures for the codebase-memory test suite.

Fixture design principles:
  - External dependencies (ChromaDB, embedding providers, git) are always mocked.
    Tests should run offline and without any running services.
  - The ChromaDB EphemeralClient provides a real in-process Chroma instance
    so that collection/query/upsert logic is tested against actual Chroma code,
    not a hand-rolled mock. This catches Chroma API quirks that a pure mock
    would hide.
  - Embedding vectors are deterministic: the mock always returns vectors of the
    configured dimension filled with 0.1. This keeps test assertions stable.
  - The SCM mock returns a controlled temp directory populated with known files,
    so pipeline tests can assert exact chunk counts and metadata values.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import chromadb
import pytest
import pytest_asyncio

from src.config import AppConfig, ChunkingConfig, EmbeddingConfig, SCMConfig
from config.defaults import DEFAULT_IGNORE_PATTERNS


# ---------------------------------------------------------------------------
# Configuration fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def app_config() -> AppConfig:
    """Return a minimal AppConfig suitable for testing."""
    return AppConfig(
        embedding=EmbeddingConfig(
            provider="ollama",
            url="http://localhost:11434",
            model="nomic-embed-text",
            api_key=None,
            dimensions=4,   # tiny vectors keep test data fast
        ),
        chunking=ChunkingConfig(
            max_chunk_size=128,
            overlap=0.2,
            ignore_patterns=list(DEFAULT_IGNORE_PATTERNS),
        ),
        scm=SCMConfig(
            provider="local",
            url=None,
            token=None,
        ),
        chroma_host="localhost",
        chroma_port=8000,
        mcp_transport="stdio",
        n_results=5,
    )


# ---------------------------------------------------------------------------
# ChromaDB fixture — in-process, no server needed
# ---------------------------------------------------------------------------


@pytest.fixture
def chroma_client():
    """Return a ChromaDB EphemeralClient (in-memory, no HTTP).

    EphemeralClient provides a fully functional Chroma instance that lives
    only for the duration of the test. No port conflicts, no cleanup needed.
    """
    return chromadb.EphemeralClient()


@pytest_asyncio.fixture
async def chroma_store(chroma_client):
    """Return a ChromaStore backed by the ephemeral in-process client.

    Patches the module-level _client in chroma.py so that get_store() returns
    this test instance rather than trying to connect to a real ChromaDB server.

    Note on isolation: ChromaDB's Rust backend may share global state across
    EphemeralClient() instances within the same process. We therefore delete all
    existing collections at fixture setup so every test starts with a clean store,
    regardless of what previous tests in the session may have left behind.
    """
    from src.store.chroma import ChromaStore
    import src.store.chroma as chroma_module

    # Clean slate: remove any collections left over from previous tests.
    for collection in chroma_client.list_collections():
        try:
            chroma_client.delete_collection(collection.name)
        except Exception:
            pass  # best-effort cleanup

    store = ChromaStore.__new__(ChromaStore)
    store._host = "localhost"
    store._port = 8000
    store._client = chroma_client  # inject the ephemeral client directly

    chroma_module._store = store
    yield store
    chroma_module._store = None


# ---------------------------------------------------------------------------
# Embedding client mock
# ---------------------------------------------------------------------------


class FakeEmbeddingClient:
    """Returns deterministic vectors of the configured dimension.

    Using 0.1 for all values means cosine similarity between any two vectors
    is 1.0 (identical direction), which keeps retrieval tests predictable.
    """

    def __init__(self, dimensions: int = 4) -> None:
        self.dimensions = dimensions
        self.call_count = 0
        self.last_texts: list[str] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        self.last_texts = list(texts)
        return [[0.1] * self.dimensions for _ in texts]


@pytest.fixture
def fake_embedding_client(app_config) -> FakeEmbeddingClient:
    """Return a FakeEmbeddingClient and wire it into the module singleton."""
    import src.embedding.client as embed_module

    client = FakeEmbeddingClient(dimensions=app_config.embedding.dimensions)
    embed_module._client = client
    yield client
    embed_module._client = None


# ---------------------------------------------------------------------------
# SCM client mock — returns a temp directory with known files
# ---------------------------------------------------------------------------


class FakeSCMClient:
    """Returns a temporary directory containing a small, known file tree.

    The tree is:
      repo_root/
        main.py           — Python file with one function
        src/
          auth.py         — Python file with two functions
        README.md         — Markdown file
        config.yaml       — YAML file (should be indexed)
        node_modules/     — Should be ignored by default patterns
          package.json

    Tests that verify chunk counts or metadata can rely on this known structure.
    """

    def __init__(self) -> None:
        self._temp_dir: Path | None = None
        self.clone_calls: list[tuple[str, str]] = []
        self.cleanup_calls: list[Path] = []

    async def clone_to_temp(self, repo: str, ref: str) -> Path:
        self.clone_calls.append((repo, ref))
        self._temp_dir = Path(tempfile.mkdtemp(prefix="codebase-memory-test-"))
        _populate_test_repo(self._temp_dir)
        return self._temp_dir

    async def cleanup(self, path: Path) -> None:
        self.cleanup_calls.append(path)
        # Don't actually delete — pytest's tmp_path cleanup handles it.


def _populate_test_repo(root: Path) -> None:
    """Write a small, known file tree into *root* for testing."""
    # main.py
    (root / "main.py").write_text(
        "def main():\n    print('hello')\n\nif __name__ == '__main__':\n    main()\n"
    )

    # src/auth.py
    src = root / "src"
    src.mkdir()
    (src / "auth.py").write_text(
        "def authenticate(token: str) -> bool:\n"
        "    return token == 'secret'\n\n"
        "def logout(user_id: str) -> None:\n"
        "    pass\n"
    )

    # README.md
    (root / "README.md").write_text("# Test Project\n\nA test repository.\n")

    # config.yaml
    (root / "config.yaml").write_text("setting: value\n")

    # node_modules (should be ignored)
    nm = root / "node_modules"
    nm.mkdir()
    (nm / "package.json").write_text('{"name": "dep"}\n')


@pytest.fixture
def fake_scm_client() -> FakeSCMClient:
    """Return a FakeSCMClient and wire it into the module singleton."""
    import src.scm.client as scm_module

    client = FakeSCMClient()
    scm_module._client = client
    yield client
    scm_module._client = None
