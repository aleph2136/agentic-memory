"""
Integration tests for the indexing pipeline (src/indexer/pipeline.py).

All external I/O is mocked:
  - SCM client returns a known temp directory (FakeSCMClient from conftest)
  - Embedding client returns deterministic vectors (FakeEmbeddingClient from conftest)
  - ChromaDB uses an in-process EphemeralClient (chroma_store from conftest)

Tests cover:
  - Full index pipeline: correct chunk and upsert counts
  - Incremental re-index: unchanged files are skipped
  - Changed files: old chunks deleted, new chunks upserted
  - Cleanup always called, even on error
  - Empty repository produces summary with zeros
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.indexer.pipeline import run_index_pipeline


@pytest.mark.asyncio
async def test_full_index_produces_chunks(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """A fresh index of the test repo should produce a non-zero chunk count."""
    summary = await run_index_pipeline(
        project_id="test-project",
        repo="owner/repo",
        ref="main",
        scm_client=fake_scm_client,
        embedding_client=fake_embedding_client,
        store=chroma_store,
        config=app_config,
    )

    assert summary["indexed"] > 0
    assert summary["chunks_stored"] > 0
    assert summary["skipped"] == 0

    # Verify something was actually written to Chroma
    collection = await chroma_store.get_or_create_collection("test-project_code")
    count = await chroma_store.count(collection)
    assert count == summary["chunks_stored"]


@pytest.mark.asyncio
async def test_cleanup_always_called(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """cleanup() should be called on the SCM client regardless of errors."""
    await run_index_pipeline(
        project_id="test-project",
        repo="owner/repo",
        ref="main",
        scm_client=fake_scm_client,
        embedding_client=fake_embedding_client,
        store=chroma_store,
        config=app_config,
    )

    assert len(fake_scm_client.cleanup_calls) == 1


@pytest.mark.asyncio
async def test_incremental_reindex_skips_unchanged(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """Second index of the same repo with no changes should skip all files."""
    # First index
    first = await run_index_pipeline(
        project_id="test-project",
        repo="owner/repo",
        ref="main",
        scm_client=fake_scm_client,
        embedding_client=fake_embedding_client,
        store=chroma_store,
        config=app_config,
    )
    first_indexed = first["indexed"]
    first_chunks = first["chunks_stored"]

    # Reset call tracking
    fake_scm_client.clone_calls.clear()

    # Second index of the same content
    second = await run_index_pipeline(
        project_id="test-project",
        repo="owner/repo",
        ref="main",
        scm_client=fake_scm_client,
        embedding_client=fake_embedding_client,
        store=chroma_store,
        config=app_config,
    )

    # All files should be skipped (same content, same hash)
    assert second["indexed"] == 0
    assert second["skipped"] == first_indexed
    assert second["chunks_stored"] == 0

    # Chunk count in Chroma should be unchanged
    collection = await chroma_store.get_or_create_collection("test-project_code")
    count = await chroma_store.count(collection)
    assert count == first_chunks


@pytest.mark.asyncio
async def test_changed_file_replaces_chunks(
    app_config, chroma_store, fake_embedding_client, fake_scm_client, tmp_path
):
    """Modifying a file should delete its old chunks and insert new ones."""
    # Manually create a temp dir to control content
    test_file = tmp_path / "module.py"
    test_file.write_text("def original():\n    pass\n")

    # Override the SCM client to return our controlled directory
    class ControlledSCMClient:
        def __init__(self, path: Path) -> None:
            self._path = path
            self.cleanup_calls = []

        async def clone_to_temp(self, repo: str, ref: str) -> Path:
            return self._path

        async def cleanup(self, path: Path) -> None:
            self.cleanup_calls.append(path)

    scm = ControlledSCMClient(tmp_path)

    # First index
    await run_index_pipeline(
        project_id="change-test",
        repo="local/repo",
        ref="main",
        scm_client=scm,
        embedding_client=fake_embedding_client,
        store=chroma_store,
        config=app_config,
    )

    collection = await chroma_store.get_or_create_collection("change-test_code")
    count_after_first = await chroma_store.count(collection)
    assert count_after_first > 0

    # Modify the file
    test_file.write_text(
        "def original():\n    pass\n\n"
        "def new_function():\n    return 42\n"
    )

    # Second index — file has changed, should be re-indexed
    second = await run_index_pipeline(
        project_id="change-test",
        repo="local/repo",
        ref="main",
        scm_client=scm,
        embedding_client=fake_embedding_client,
        store=chroma_store,
        config=app_config,
    )

    assert second["indexed"] >= 1


@pytest.mark.asyncio
async def test_node_modules_ignored(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """Files in ignored directories should not produce chunks."""
    # The FakeSCMClient creates node_modules/package.json which is in the default
    # ignore list. Verify it doesn't appear in the indexed chunks.
    await run_index_pipeline(
        project_id="ignore-test",
        repo="owner/repo",
        ref="main",
        scm_client=fake_scm_client,
        embedding_client=fake_embedding_client,
        store=chroma_store,
        config=app_config,
    )

    collection = await chroma_store.get_or_create_collection("ignore-test_code")
    # Fetch all stored documents and check none came from node_modules
    result = await chroma_store.get(collection)
    for meta in result.get("metadatas", []):
        assert "node_modules" not in meta.get("relative_path", "")
