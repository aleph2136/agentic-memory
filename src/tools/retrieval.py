"""
Retrieval tool handlers — search_codebase, search_memory, get_chunk.

All three tools embed a query string, query ChromaDB for the nearest vectors,
and return results in the clean schema that MCP clients (coding agents) expect.

Return shape consistency
------------------------
Both search tools and get_chunk return results in the same shape:
  {
    "chunk_id":  str,
    "content":   str,
    "distance":  float,   # semantic distance (lower = more similar; 0 = identical)
    "metadata": {
      "relative_path": str,   # for code chunks
      "repo":           str,
      "ref":            str,
      "start_line":     int,
      "end_line":       int,
      "symbol":         str | null,
      "language":       str,
      "file_hash":      str,
      "indexed_at":     str,
    }
  }

Memory results use a different metadata shape (see SPEC.md MEMORY_METADATA_SCHEMA).

Staleness signal
----------------
The indexed_at timestamp and file_hash in every result give agents a staleness
signal: a chunk indexed months ago, or one from a file whose hash has changed,
might not reflect the current code. Agents should always read the actual file
before acting on a retrieved chunk.
"""

from __future__ import annotations

import json

from src.config import get_config
from src.embedding.client import get_client as get_embedding_client
from src.exceptions import ChunkNotFoundError, ProjectNotFoundError
from src.store.chroma import REGISTRY_COLLECTION, get_store


async def search_codebase(
    project_id: str,
    query: str,
    n_results: int | None = None,
) -> list[dict]:
    """Semantic search over the project's indexed source code.

    Embed *query* and return the *n_results* most similar code chunks.
    Use the returned metadata (relative_path, start_line) to locate the
    actual file before making changes — retrieval results reflect index time.

    Args:
        project_id: The project to search.
        query:      Natural-language or code description of what you're looking for.
        n_results:  Number of results to return (default from config).

    Returns:
        List of result dicts, ordered by relevance (closest first).

    Raises:
        ProjectNotFoundError: If *project_id* does not exist.
    """
    config = get_config()
    store = get_store()
    embedding_client = get_embedding_client()

    await _assert_project_exists(project_id, store)

    code_collection = await store.get_or_create_collection(
        name=f"{project_id}_code",
        dimensions=config.embedding.dimensions,
    )

    query_embedding = await embedding_client.embed([query])
    count = await store.count(code_collection)

    # Can't request more results than exist; Chroma raises an error if n > count.
    effective_n = min(n_results or config.n_results, max(1, count))

    raw = await store.query(
        collection=code_collection,
        query_embeddings=query_embedding,
        n_results=effective_n,
    )

    return _format_code_results(raw)


async def search_memory(
    project_id: str,
    query: str,
    n_results: int | None = None,
) -> list[dict]:
    """Semantic search over agent-written memories for this project.

    Useful for recalling decisions, patterns, or notes that were saved in
    a previous session via save_memory.

    Args:
        project_id: The project whose memories to search.
        query:      Natural-language description of what you're looking for.
        n_results:  Number of results to return (default from config).

    Returns:
        List of result dicts, ordered by relevance (closest first).

    Raises:
        ProjectNotFoundError: If *project_id* does not exist.
    """
    config = get_config()
    store = get_store()
    embedding_client = get_embedding_client()

    await _assert_project_exists(project_id, store)

    memory_collection = await store.get_or_create_collection(
        name=f"{project_id}_memory"
    )

    query_embedding = await embedding_client.embed([query])
    count = await store.count(memory_collection)

    if count == 0:
        return []

    effective_n = min(n_results or config.n_results, count)

    raw = await store.query(
        collection=memory_collection,
        query_embeddings=query_embedding,
        n_results=effective_n,
    )

    return _format_memory_results(raw)


async def get_chunk(chunk_id: str) -> dict:
    """Fetch a specific chunk by its ID without re-running a semantic query.

    Use this when you already have a chunk_id from a previous search result
    and want to re-retrieve its content or metadata.

    Args:
        chunk_id: The chunk_id field from a previous search_codebase result.

    Returns:
        Single result dict in the same shape as search_codebase results.

    Raises:
        ChunkNotFoundError: If no chunk with this ID exists in any collection.
    """
    store = get_store()

    # Parse the project_id from the chunk ID so we know which collection to check.
    # Chunk IDs are "{project_id}:{safe_path}:{start}:{end}".
    # Memory IDs are "{project_id}:{uuid}".
    # Both start with the project_id prefix separated by ":".
    if ":" not in chunk_id:
        raise ChunkNotFoundError(chunk_id)

    project_id = chunk_id.split(":", 1)[0]

    # Try the code collection first, then the memory collection.
    for collection_suffix in ("_code", "_memory"):
        collection = await store.get_or_create_collection(
            name=f"{project_id}{collection_suffix}"
        )
        result = await store.get(collection, ids=[chunk_id])

        if result["ids"]:
            is_memory = collection_suffix == "_memory"
            return _format_single_result(
                chunk_id=result["ids"][0],
                document=result["documents"][0],
                metadata=result["metadatas"][0],
                distance=0.0,   # distance is undefined for exact-ID lookups
                is_memory=is_memory,
            )

    raise ChunkNotFoundError(chunk_id)


# ---------------------------------------------------------------------------
# Result formatting helpers
# ---------------------------------------------------------------------------


def _format_code_results(raw: dict) -> list[dict]:
    """Convert raw Chroma query output to the clean search result schema."""
    results = []

    # Chroma returns lists-of-lists (one inner list per query vector).
    # We always send one query vector, so we take index [0].
    ids = raw.get("ids", [[]])[0]
    documents = raw.get("documents", [[]])[0]
    metadatas = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0]

    for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
        results.append(
            _format_single_result(
                chunk_id=chunk_id,
                document=doc,
                metadata=meta,
                distance=dist,
                is_memory=False,
            )
        )

    return results


def _format_memory_results(raw: dict) -> list[dict]:
    """Convert raw Chroma query output to the clean memory result schema."""
    results = []

    ids = raw.get("ids", [[]])[0]
    documents = raw.get("documents", [[]])[0]
    metadatas = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0]

    for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
        results.append(
            _format_single_result(
                chunk_id=chunk_id,
                document=doc,
                metadata=meta,
                distance=dist,
                is_memory=True,
            )
        )

    return results


def _format_single_result(
    chunk_id: str,
    document: str,
    metadata: dict,
    distance: float,
    is_memory: bool,
) -> dict:
    """Format one chunk into the standard result shape."""
    if is_memory:
        # Deserialise tags from the JSON string stored in Chroma.
        raw_tags = metadata.get("tags", "[]")
        try:
            tags = json.loads(raw_tags)
        except (json.JSONDecodeError, TypeError):
            tags = []

        formatted_meta = {
            "project_id": metadata.get("project_id", ""),
            "tags": tags,
            "created_at": metadata.get("created_at", ""),
            "updated_at": metadata.get("updated_at", ""),
        }
    else:
        formatted_meta = {
            "relative_path": metadata.get("relative_path", ""),
            "repo": metadata.get("repo", ""),
            "ref": metadata.get("ref", ""),
            "start_line": metadata.get("start_line", 0),
            "end_line": metadata.get("end_line", 0),
            "symbol": metadata.get("symbol") or None,  # empty string → None
            "language": metadata.get("language", ""),
            "file_hash": metadata.get("file_hash", ""),
            "indexed_at": metadata.get("indexed_at", ""),
        }

    return {
        "chunk_id": chunk_id,
        "content": document,
        "distance": distance,
        "metadata": formatted_meta,
    }


# ---------------------------------------------------------------------------
# Shared utility
# ---------------------------------------------------------------------------


async def _assert_project_exists(project_id: str, store) -> None:
    """Raise ProjectNotFoundError if *project_id* is not in the registry."""
    registry = await store.get_or_create_collection(REGISTRY_COLLECTION)
    result = await store.get(registry, ids=[project_id])
    if not result["ids"]:
        raise ProjectNotFoundError(project_id)
