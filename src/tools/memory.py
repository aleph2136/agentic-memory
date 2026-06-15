"""
Memory tool handlers — save, update, and delete agent-written memories.

Memories are freeform text that the agent persists about a project: architectural
decisions, patterns, notes, anything that should survive across sessions. They live
in the "{project_id}_memory" ChromaDB collection and are semantically searchable
(see retrieval.py: search_memory).

Memory ID encoding
------------------
Memory IDs are encoded as "{project_id}:{uuid}" so that update_memory and
delete_memory can recover the project_id without scanning all collections.
This avoids an expensive cross-collection search just to find which project
owns a given memory.

Tags serialisation
------------------
ChromaDB only supports str/int/float/bool as metadata values. The tags field
(list[str]) is stored as a JSON-serialised string and deserialised on read.
This is consistent with how the retrieval layer handles tags on the way out.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from src.embedding.client import get_client as get_embedding_client
from src.exceptions import ChunkNotFoundError, ProjectNotFoundError
from src.store.chroma import REGISTRY_COLLECTION, get_store


def _now_iso() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _parse_project_id(memory_id: str) -> str:
    """Extract the project_id from a memory ID of the form '{project_id}:{uuid}'.

    Raises:
        ValueError: If the memory_id does not contain a colon separator.
    """
    if ":" not in memory_id:
        raise ValueError(
            f"Invalid memory_id format: '{memory_id}'. "
            "Expected '{project_id}:{uuid}'."
        )
    return memory_id.split(":", 1)[0]


async def save_memory(
    project_id: str,
    content: str,
    tags: list[str] | None = None,
) -> dict:
    """Persist an agent-written memory for *project_id*.

    The memory is embedded and stored in the project's memory collection so
    that it can be retrieved later via search_memory.

    Args:
        project_id: The project this memory belongs to.
        content:    The text to remember (decision, pattern, note, etc.).
        tags:       Optional list of labels for filtering (e.g. ["auth", "jwt"]).

    Returns:
        {"memory_id": str, "created_at": str}

    Raises:
        ProjectNotFoundError: If *project_id* does not exist in the registry.
    """
    store = get_store()
    embedding_client = get_embedding_client()

    # Verify the project exists before storing a memory for it.
    registry = await store.get_or_create_collection(REGISTRY_COLLECTION)
    result = await store.get(registry, ids=[project_id])
    if not result["ids"]:
        raise ProjectNotFoundError(project_id)

    memory_collection = await store.get_or_create_collection(
        name=f"{project_id}_memory"
    )

    memory_id = f"{project_id}:{uuid.uuid4()}"
    now = _now_iso()
    tag_list = tags or []

    embedding = await embedding_client.embed([content])

    await store.upsert(
        collection=memory_collection,
        ids=[memory_id],
        documents=[content],
        metadatas=[{
            "project_id": project_id,
            "tags": json.dumps(tag_list),   # stored as JSON string; list not supported
            "created_at": now,
            "updated_at": now,
        }],
        embeddings=embedding,
    )

    return {"memory_id": memory_id, "created_at": now}


async def update_memory(memory_id: str, content: str) -> dict:
    """Revise a previously saved memory with new *content*.

    The updated content is re-embedded and replaces the stored vector.
    The created_at timestamp is preserved; updated_at is set to now.

    Args:
        memory_id: ID returned by a previous save_memory call.
        content:   New text to store for this memory.

    Returns:
        {"memory_id": str, "updated_at": str}

    Raises:
        ChunkNotFoundError: If *memory_id* does not exist.
        ValueError:         If *memory_id* is not in the expected format.
    """
    project_id = _parse_project_id(memory_id)
    store = get_store()
    embedding_client = get_embedding_client()

    memory_collection = await store.get_or_create_collection(
        name=f"{project_id}_memory"
    )

    # Fetch the existing record to preserve created_at and tags.
    existing = await store.get(memory_collection, ids=[memory_id])
    if not existing["ids"]:
        raise ChunkNotFoundError(memory_id)

    old_meta = existing["metadatas"][0] if existing["metadatas"] else {}
    now = _now_iso()

    embedding = await embedding_client.embed([content])

    await store.upsert(
        collection=memory_collection,
        ids=[memory_id],
        documents=[content],
        metadatas=[{
            "project_id": project_id,
            "tags": old_meta.get("tags", "[]"),
            "created_at": old_meta.get("created_at", now),
            "updated_at": now,
        }],
        embeddings=embedding,
    )

    return {"memory_id": memory_id, "updated_at": now}


async def delete_memory(memory_id: str) -> dict:
    """Remove a memory from the project's memory collection.

    Args:
        memory_id: ID returned by a previous save_memory call.

    Returns:
        {"memory_id": str, "deleted": True}

    Raises:
        ChunkNotFoundError: If *memory_id* does not exist.
        ValueError:         If *memory_id* is not in the expected format.
    """
    project_id = _parse_project_id(memory_id)
    store = get_store()

    memory_collection = await store.get_or_create_collection(
        name=f"{project_id}_memory"
    )

    existing = await store.get(memory_collection, ids=[memory_id])
    if not existing["ids"]:
        raise ChunkNotFoundError(memory_id)

    await store.delete(memory_collection, ids=[memory_id])

    return {"memory_id": memory_id, "deleted": True}
