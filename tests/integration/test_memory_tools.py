"""
Integration tests for memory tool handlers (src/tools/memory.py).

Tests call the handler functions directly (no MCP layer). External
dependencies (ChromaDB, embedding client) use the fixtures from conftest.py.

Covers:
  - save_memory: stores memory and returns a memory_id
  - update_memory: re-embeds and updates content, preserves created_at
  - delete_memory: removes memory from collection
  - Error paths: unknown project_id, unknown memory_id
"""

from __future__ import annotations

import pytest

from src.exceptions import ChunkNotFoundError, ProjectNotFoundError
from src.store.chroma import REGISTRY_COLLECTION
from src.tools.memory import delete_memory, save_memory, update_memory


async def _register_project(store, project_id: str) -> None:
    """Insert a minimal registry entry so tools can find the project."""
    registry = await store.get_or_create_collection(REGISTRY_COLLECTION)
    await store.upsert(
        collection=registry,
        ids=[project_id],
        documents=[project_id],
        metadatas=[{"name": project_id, "repo": "test/repo", "ref": "main",
                    "description": "", "scm_provider": "local",
                    "embedding_model": "test", "last_indexed_at": "", "created_at": ""}],
    )


@pytest.mark.asyncio
async def test_save_memory_returns_memory_id(chroma_store, fake_embedding_client):
    """save_memory should return a memory_id and created_at."""
    await _register_project(chroma_store, "my-project")

    result = await save_memory(
        project_id="my-project",
        content="JWT tokens expire after 24 hours.",
        tags=["auth", "jwt"],
    )

    assert "memory_id" in result
    assert "created_at" in result
    assert result["memory_id"].startswith("my-project:")


@pytest.mark.asyncio
async def test_save_memory_is_retrievable(chroma_store, fake_embedding_client):
    """A saved memory should be retrievable from Chroma by its ID."""
    await _register_project(chroma_store, "my-project")

    result = await save_memory(
        project_id="my-project",
        content="Auth middleware lives in src/auth/middleware.py.",
        tags=["auth"],
    )

    memory_id = result["memory_id"]
    collection = await chroma_store.get_or_create_collection("my-project_memory")
    stored = await chroma_store.get(collection, ids=[memory_id])

    assert stored["ids"] == [memory_id]
    assert stored["documents"][0] == "Auth middleware lives in src/auth/middleware.py."


@pytest.mark.asyncio
async def test_save_memory_raises_for_unknown_project(chroma_store, fake_embedding_client):
    """save_memory should raise ProjectNotFoundError for an unregistered project."""
    with pytest.raises(ProjectNotFoundError):
        await save_memory(project_id="nonexistent", content="some memory")


@pytest.mark.asyncio
async def test_update_memory_changes_content(chroma_store, fake_embedding_client):
    """update_memory should replace the stored document with new content."""
    await _register_project(chroma_store, "my-project")

    saved = await save_memory(
        project_id="my-project",
        content="Original content.",
    )
    memory_id = saved["memory_id"]

    result = await update_memory(memory_id=memory_id, content="Updated content.")

    assert result["memory_id"] == memory_id
    assert "updated_at" in result

    collection = await chroma_store.get_or_create_collection("my-project_memory")
    stored = await chroma_store.get(collection, ids=[memory_id])
    assert stored["documents"][0] == "Updated content."


@pytest.mark.asyncio
async def test_update_memory_preserves_created_at(chroma_store, fake_embedding_client):
    """update_memory should not change the created_at timestamp."""
    await _register_project(chroma_store, "my-project")

    saved = await save_memory(project_id="my-project", content="First version.")
    memory_id = saved["memory_id"]
    original_created_at = saved["created_at"]

    await update_memory(memory_id=memory_id, content="Second version.")

    collection = await chroma_store.get_or_create_collection("my-project_memory")
    stored = await chroma_store.get(collection, ids=[memory_id])
    assert stored["metadatas"][0]["created_at"] == original_created_at


@pytest.mark.asyncio
async def test_update_memory_raises_for_unknown_id(chroma_store, fake_embedding_client):
    """update_memory should raise ChunkNotFoundError for a non-existent memory."""
    with pytest.raises(ChunkNotFoundError):
        await update_memory(memory_id="my-project:nonexistent-uuid", content="x")


@pytest.mark.asyncio
async def test_delete_memory_removes_from_chroma(chroma_store, fake_embedding_client):
    """delete_memory should remove the memory from the collection."""
    await _register_project(chroma_store, "my-project")

    saved = await save_memory(project_id="my-project", content="To be deleted.")
    memory_id = saved["memory_id"]

    result = await delete_memory(memory_id=memory_id)
    assert result["deleted"] is True
    assert result["memory_id"] == memory_id

    collection = await chroma_store.get_or_create_collection("my-project_memory")
    stored = await chroma_store.get(collection, ids=[memory_id])
    assert stored["ids"] == []


@pytest.mark.asyncio
async def test_delete_memory_raises_for_unknown_id(chroma_store, fake_embedding_client):
    """delete_memory should raise ChunkNotFoundError if the memory doesn't exist."""
    with pytest.raises(ChunkNotFoundError):
        await delete_memory(memory_id="my-project:nonexistent-uuid")
