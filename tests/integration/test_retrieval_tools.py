"""
Integration tests for retrieval tool handlers (src/tools/retrieval.py).

Covers:
  - search_codebase: returns results with correct metadata fields
  - search_memory: returns memory results with memory metadata fields
  - get_chunk: fetches a chunk by ID from the code collection
  - get_chunk: fetches a memory by ID from the memory collection
  - Empty results: search on empty collection returns empty list
  - Error paths: ProjectNotFoundError, ChunkNotFoundError
"""

from __future__ import annotations

import pytest

from src.exceptions import ChunkNotFoundError, ProjectNotFoundError
from src.store.chroma import REGISTRY_COLLECTION
from src.tools.retrieval import get_chunk, search_codebase, search_memory
from src.tools.projects import register_project
from src.tools.memory import save_memory


async def _setup_indexed_project(
    store, scm_client, embedding_client, app_config
) -> str:
    """Register and index a test project, returning its project_id."""
    result = await register_project(
        name="Search Test",
        repo="owner/repo",
        ref="main",
    )
    return result["project_id"]


@pytest.mark.asyncio
async def test_search_codebase_returns_results(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """search_codebase should return a non-empty list for an indexed project."""
    project_id = await _setup_indexed_project(
        chroma_store, fake_scm_client, fake_embedding_client, app_config
    )

    results = await search_codebase(project_id=project_id, query="authentication")

    assert isinstance(results, list)
    assert len(results) > 0


@pytest.mark.asyncio
async def test_search_codebase_result_shape(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """Every search result should have chunk_id, content, distance, and metadata."""
    project_id = await _setup_indexed_project(
        chroma_store, fake_scm_client, fake_embedding_client, app_config
    )

    results = await search_codebase(project_id=project_id, query="function")

    for result in results:
        assert "chunk_id" in result
        assert "content" in result
        assert "distance" in result
        assert "metadata" in result

        meta = result["metadata"]
        assert "relative_path" in meta
        assert "repo" in meta
        assert "ref" in meta
        assert "start_line" in meta
        assert "end_line" in meta
        assert "language" in meta
        assert "file_hash" in meta
        assert "indexed_at" in meta


@pytest.mark.asyncio
async def test_search_codebase_respects_n_results(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """n_results parameter should limit the number of results returned."""
    project_id = await _setup_indexed_project(
        chroma_store, fake_scm_client, fake_embedding_client, app_config
    )

    results = await search_codebase(project_id=project_id, query="code", n_results=2)

    assert len(results) <= 2


@pytest.mark.asyncio
async def test_search_codebase_raises_for_unknown_project(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """search_codebase should raise ProjectNotFoundError for unknown projects."""
    with pytest.raises(ProjectNotFoundError):
        await search_codebase(project_id="nonexistent", query="test")


@pytest.mark.asyncio
async def test_search_memory_returns_memory_results(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """search_memory should return memories saved for the project."""
    project_id = await _setup_indexed_project(
        chroma_store, fake_scm_client, fake_embedding_client, app_config
    )

    # Save a memory to search for
    await save_memory(
        project_id=project_id,
        content="Authentication uses JWT with RS256 signing.",
        tags=["auth", "jwt"],
    )

    results = await search_memory(project_id=project_id, query="JWT authentication")

    assert len(results) > 0
    result = results[0]
    assert "content" in result
    assert "metadata" in result
    meta = result["metadata"]
    assert "project_id" in meta
    assert "tags" in meta
    assert isinstance(meta["tags"], list)   # should be deserialised, not a JSON string
    assert "created_at" in meta
    assert "updated_at" in meta


@pytest.mark.asyncio
async def test_search_memory_empty_when_no_memories(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """search_memory should return an empty list when no memories have been saved."""
    project_id = await _setup_indexed_project(
        chroma_store, fake_scm_client, fake_embedding_client, app_config
    )

    results = await search_memory(project_id=project_id, query="anything")

    assert results == []


@pytest.mark.asyncio
async def test_get_chunk_retrieves_by_id(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """get_chunk should return the same result shape as search_codebase."""
    project_id = await _setup_indexed_project(
        chroma_store, fake_scm_client, fake_embedding_client, app_config
    )

    # Get one chunk ID from a search result
    results = await search_codebase(project_id=project_id, query="function")
    assert results, "Need at least one chunk to test get_chunk"

    chunk_id = results[0]["chunk_id"]
    result = await get_chunk(chunk_id=chunk_id)

    assert result["chunk_id"] == chunk_id
    assert "content" in result
    assert "metadata" in result


@pytest.mark.asyncio
async def test_get_chunk_retrieves_memory_by_id(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """get_chunk should also work for memory IDs (not just code chunk IDs)."""
    project_id = await _setup_indexed_project(
        chroma_store, fake_scm_client, fake_embedding_client, app_config
    )

    saved = await save_memory(
        project_id=project_id,
        content="Architecture decision: use hexagonal architecture.",
    )
    memory_id = saved["memory_id"]

    result = await get_chunk(chunk_id=memory_id)

    assert result["chunk_id"] == memory_id
    assert result["content"] == "Architecture decision: use hexagonal architecture."


@pytest.mark.asyncio
async def test_get_chunk_raises_for_unknown_id(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """get_chunk should raise ChunkNotFoundError for an ID that doesn't exist."""
    with pytest.raises(ChunkNotFoundError):
        await get_chunk(chunk_id="nonexistent-project:path:1:10")
