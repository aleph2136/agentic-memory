"""
ChromaDB access layer for codebase-memory.

Why this wrapper exists
-----------------------
ChromaDB's Python client is synchronous. Our MCP tool handlers are async
(they run inside an asyncio event loop). To prevent the sync Chroma calls
from blocking the event loop — which would stall all concurrent requests —
every method in ChromaStore runs its Chroma operation inside a thread pool
via anyio.to_thread.run_sync(). This keeps the event loop free while the
database I/O completes on a worker thread.

Collection naming conventions
------------------------------
  {project_id}_code    — source file chunks (high volume, semantic search target)
  {project_id}_memory  — agent-written memories (lower volume)
  _registry            — project metadata (non-vector; no embeddings stored here)

The registry is a special ChromaDB collection used as a lightweight key-value
store for project metadata (name, repo, ref, scm_provider, embedding_model,
last_indexed_at). Using Chroma avoids introducing a second storage dependency
(SQLite, Redis, etc.).

Metadata value types
---------------------
ChromaDB only supports str, int, float, and bool as metadata field values.
List values (e.g. tags: list[str]) must be JSON-serialised before storage
and deserialised on read. This serialisation lives in the tool layer
(src/tools/memory.py), not here, so the store stays format-agnostic.
"""

from __future__ import annotations

from typing import Any

import anyio
import chromadb
import chromadb.errors

# The module-level singleton. Initialised by init_store() at server startup.
_store: "ChromaStore | None" = None

# Name of the special non-vector collection used as the project registry.
# Note: ChromaDB requires collection names to start and end with [a-zA-Z0-9],
# so we cannot use a leading underscore here.
REGISTRY_COLLECTION = "project-registry"


class ChromaStore:
    """Thin async wrapper around the synchronous ChromaDB HTTP client.

    All public methods are async coroutines. Internally they delegate to the
    sync Chroma client running on a thread-pool worker via anyio so that the
    asyncio event loop is never blocked.

    Usage:
        store = ChromaStore(host="localhost", port=8000)
        collection = await store.get_or_create_collection("my_project_code", 768)
        await store.upsert(collection, ids=[...], embeddings=[...], ...)
    """

    def __init__(self, host: str, port: int) -> None:
        # The chromadb.HttpClient is created lazily on first use so that
        # a ChromaStore can be constructed before ChromaDB is reachable
        # (e.g. during server startup before the health check passes).
        self._host = host
        self._port = port
        self._client: chromadb.HttpClient | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_client(self) -> chromadb.HttpClient:
        """Return the shared HTTP client, creating it on first call."""
        if self._client is None:
            self._client = chromadb.HttpClient(
                host=self._host,
                port=self._port,
            )
        return self._client

    async def _run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute *fn* with *args*/*kwargs* on a thread-pool worker.

        This is the core helper that makes every sync Chroma operation
        safe to call from async code without blocking the event loop.
        """
        return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    async def get_or_create_collection(
        self,
        name: str,
        dimensions: int | None = None,
    ) -> chromadb.Collection:
        """Return an existing collection by name, or create it if absent.

        Args:
            name:       Collection name (e.g. "my_project_code").
            dimensions: Expected embedding size. Only used when creating a new
                        collection; ignored if the collection already exists.

        Returns:
            The ChromaDB Collection object for use in subsequent operations.
        """
        metadata: dict[str, Any] = {}
        if dimensions is not None:
            # Chroma uses this to validate that embeddings match the collection.
            metadata["hnsw:space"] = "cosine"

        return await self._run(
            self._get_client().get_or_create_collection,
            name=name,
            metadata=metadata if metadata else None,
        )

    async def list_collections(self) -> list[str]:
        """Return the names of all collections in the database."""
        collections = await self._run(self._get_client().list_collections)
        return [c.name for c in collections]

    async def delete_collection(self, name: str) -> None:
        """Delete a collection and all its data. Used when re-indexing from scratch."""
        await self._run(self._get_client().delete_collection, name)

    # ------------------------------------------------------------------
    # Data operations
    # ------------------------------------------------------------------

    async def upsert(
        self,
        collection: chromadb.Collection,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]] | None = None,
    ) -> None:
        """Insert or replace documents in *collection*.

        Upsert semantics: if an ID already exists its document, metadata, and
        embedding are replaced. This is how re-indexing a changed file works —
        the old chunks for a file are deleted first, then the new ones are
        upserted, ensuring there is never a mix of old and new chunks.

        Args:
            embeddings: Required for code/memory collections.
                        Omit for the registry collection (no vectors stored there).
        """
        kwargs: dict[str, Any] = {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
        }
        if embeddings is not None:
            kwargs["embeddings"] = embeddings

        await self._run(collection.upsert, **kwargs)

    async def query(
        self,
        collection: chromadb.Collection,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Semantic search: find the *n_results* nearest neighbours to *query_embeddings*.

        Args:
            query_embeddings: One embedding vector per query (usually just one).
            n_results:        Number of results to return.
            where:            Optional metadata filter (Chroma $eq/$and/$or syntax).

        Returns:
            Raw Chroma query response dict with keys: ids, documents, metadatas, distances.
        """
        kwargs: dict[str, Any] = {
            "query_embeddings": query_embeddings,
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        return await self._run(collection.query, **kwargs)

    async def get(
        self,
        collection: chromadb.Collection,
        ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Fetch documents by exact ID or metadata filter (no semantic search).

        Used for:
          - Registry lookups (fetch a specific project's metadata by project_id)
          - get_chunk (fetch one chunk by its deterministic ID)
          - list_projects (fetch all registry entries with no filter)

        Returns:
            Raw Chroma get response dict with keys: ids, documents, metadatas.
        """
        kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
        if ids is not None:
            kwargs["ids"] = ids
        if where is not None:
            kwargs["where"] = where

        return await self._run(collection.get, **kwargs)

    async def delete(
        self,
        collection: chromadb.Collection,
        ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> None:
        """Remove documents from *collection* by ID or metadata filter.

        The *where* filter is used to delete all chunks for a file path:
            await store.delete(col, where={"relative_path": "src/auth.py"})

        This is called before re-upserting a changed file to prevent stale
        chunks from remaining alongside the new ones.
        """
        kwargs: dict[str, Any] = {}
        if ids is not None:
            kwargs["ids"] = ids
        if where is not None:
            kwargs["where"] = where

        await self._run(collection.delete, **kwargs)

    async def count(self, collection: chromadb.Collection) -> int:
        """Return the number of documents currently stored in *collection*."""
        return await self._run(collection.count)

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    async def health_check(self) -> bool:
        """Return True if ChromaDB is reachable, False otherwise.

        Called at server startup to verify connectivity before the server
        begins accepting tool calls.
        """
        try:
            await self._run(self._get_client().heartbeat)
            return True
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Module-level singleton management
# ---------------------------------------------------------------------------


def init_store(host: str, port: int) -> ChromaStore:
    """Create the module-level ChromaStore singleton and return it.

    Call this once at server startup. All subsequent calls to get_store()
    return the same instance.
    """
    global _store
    _store = ChromaStore(host=host, port=port)
    return _store


def get_store() -> ChromaStore:
    """Return the shared ChromaStore, raising if init_store() was never called."""
    if _store is None:
        raise RuntimeError(
            "ChromaStore is not initialised. "
            "Call init_store() during server startup before using get_store()."
        )
    return _store
