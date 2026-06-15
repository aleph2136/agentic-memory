"""
codebase-memory MCP Server — entry point and tool registration.

This file does two things:
  1. Defines a startup sequence that initialises the database connection,
     embedding client, and SCM client before the server starts accepting calls.
  2. Registers all 10 MCP tools by wrapping the handler functions from the
     tools/ package with @mcp.tool() decorators.

Why keep tool logic in tools/ and only registrations here?
-----------------------------------------------------------
The @mcp.tool() decorator is a FastMCP concern; the actual business logic
is not. Separating them means tool handlers are plain async functions that
can be called and tested directly without going through the MCP layer.
server.py stays thin — it's a wiring file, not an implementation file.

Transport modes
---------------
  SSE (default) — HTTP server at http://0.0.0.0:8080/sse
                  Used when running inside Docker or as a remote MCP server.
                  Set MCP_TRANSPORT=sse or leave unset.
  stdio         — Standard input/output stream protocol.
                  Used for local testing without Docker, or by tools that
                  manage the server process directly.
                  Set MCP_TRANSPORT=stdio.
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

from mcp.server.fastmcp import FastMCP

from src.config import get_config, load_config
from src.embedding.client import init_embedding_client
from src.exceptions import (
    ChunkNotFoundError,
    ProjectAlreadyExistsError,
    ProjectNotFoundError,
)
from src.scm.client import init_scm_client
from src.store.chroma import REGISTRY_COLLECTION, get_store, init_store

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("codebase-memory")

# ---------------------------------------------------------------------------
# Startup / shutdown lifecycle
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(server: FastMCP) -> AsyncIterator[None]:
    """Initialise all external connections before the server begins serving requests.

    Runs once at startup. If any step fails, the server exits rather than
    starting in a broken state (e.g. accepting tool calls it can't fulfil).
    """
    config = load_config()
    logger.info("Configuration loaded (embedding=%s, scm=%s)", config.embedding.provider, config.scm.provider)

    # Initialise ChromaDB connection and verify connectivity.
    store = init_store(host=config.chroma_host, port=config.chroma_port)
    if not await store.health_check():
        logger.error(
            "ChromaDB is not reachable at %s:%s — check that the chroma container is running.",
            config.chroma_host,
            config.chroma_port,
        )
        sys.exit(1)
    logger.info("ChromaDB connected at %s:%s", config.chroma_host, config.chroma_port)

    # Ensure the project registry collection exists.
    await store.get_or_create_collection(REGISTRY_COLLECTION)

    # Initialise the embedding client (no connectivity check here —
    # we only discover connectivity issues when the first embed() call is made).
    init_embedding_client(config.embedding)
    logger.info("Embedding client: %s @ %s", config.embedding.model, config.embedding.url)

    # Initialise the SCM client.
    init_scm_client(config.scm)
    logger.info("SCM provider: %s", config.scm.provider)

    logger.info("codebase-memory MCP server ready")
    yield
    # No explicit cleanup needed — connections are closed when the process exits.


# ---------------------------------------------------------------------------
# MCP server instance
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="codebase-memory",
    instructions=(
        "A semantic memory server for codebases. "
        "Use register_project once to index a repo, then search_codebase to find relevant "
        "code, and save_memory to persist decisions across sessions. "
        "Always read the actual file before acting — retrieval results reflect index time, "
        "not current state."
    ),
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Project management tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def register_project(
    name: str,
    repo: str,
    description: str = "",
    ref: str = "main",
) -> dict:
    """Register a new project and immediately index its codebase.

    Call this once per project. After registration, use search_codebase to
    locate code and get_project_structure for high-level orientation.

    Args:
        name:        Human-readable project name (e.g. "My Backend API").
                     Slugified to produce the project_id (e.g. "my-backend-api").
        repo:        Repository identifier for the configured SCM provider.
                     GitHub/GitLab/Bitbucket: "owner/repo-name"
                     Local provider: absolute path (e.g. "/home/me/project")
        description: Optional description stored in the project registry.
        ref:         Branch, tag, or commit SHA to index (default: "main").

    Returns:
        {"project_id": str, "indexed": int, "skipped": int, "chunks_stored": int}
    """
    from src.tools.projects import register_project as _impl
    try:
        return await _impl(name=name, repo=repo, description=description or None, ref=ref)
    except ProjectAlreadyExistsError as exc:
        return {"error": "project_already_exists", "message": str(exc)}


@mcp.tool()
async def reindex_project(project_id: str, ref: str = "") -> dict:
    """Re-index an existing project. Only changed files are re-embedded.

    Args:
        project_id: The project_id returned by register_project.
        ref:        Branch/tag/commit to index. Defaults to the ref used at registration.

    Returns:
        {"project_id": str, "indexed": int, "skipped": int, "chunks_stored": int}
    """
    from src.tools.projects import reindex_project as _impl
    try:
        return await _impl(project_id=project_id, ref=ref or None)
    except ProjectNotFoundError as exc:
        return {"error": "project_not_found", "message": str(exc)}


@mcp.tool()
async def list_projects() -> list[dict]:
    """Return all registered projects with name, repo, ref, and chunk counts."""
    from src.tools.projects import list_projects as _impl
    return await _impl()


@mcp.tool()
async def get_project_status(project_id: str) -> dict:
    """Return detailed status for one project, including embedding model and SCM provider.

    Args:
        project_id: The project_id returned by register_project.
    """
    from src.tools.projects import get_project_status as _impl
    try:
        return await _impl(project_id=project_id)
    except ProjectNotFoundError as exc:
        return {"error": "project_not_found", "message": str(exc)}


@mcp.tool()
async def get_project_structure(project_id: str) -> dict:
    """Return a lightweight file tree for quick orientation without a semantic query.

    Entry-point files (main.py, index.ts, src/, etc.) are flagged.
    Always read the actual file before acting — the tree reflects the current
    repo state at the indexed ref, not your local filesystem.

    Args:
        project_id: The project_id returned by register_project.
    """
    from src.tools.projects import get_project_structure as _impl
    try:
        return await _impl(project_id=project_id)
    except ProjectNotFoundError as exc:
        return {"error": "project_not_found", "message": str(exc)}


# ---------------------------------------------------------------------------
# Retrieval tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def search_codebase(
    project_id: str,
    query: str,
    n_results: int = 10,
) -> list[dict]:
    """Semantic search over indexed source code. Returns the most relevant chunks.

    Use results to locate files and line numbers, then read the actual file
    before making changes. The indexed_at and file_hash in each result tell
    you how fresh the chunk is.

    Args:
        project_id: The project to search.
        query:      Natural-language or code description (e.g. "authentication middleware").
        n_results:  Number of results to return (default: 10).

    Returns:
        List of {chunk_id, content, distance, metadata} dicts, closest first.
    """
    from src.tools.retrieval import search_codebase as _impl
    try:
        return await _impl(project_id=project_id, query=query, n_results=n_results)
    except ProjectNotFoundError as exc:
        return [{"error": "project_not_found", "message": str(exc)}]


@mcp.tool()
async def search_memory(
    project_id: str,
    query: str,
    n_results: int = 10,
) -> list[dict]:
    """Semantic search over agent-written memories for this project.

    Args:
        project_id: The project whose memories to search.
        query:      What you're looking for (e.g. "JWT authentication decision").
        n_results:  Number of results to return (default: 10).

    Returns:
        List of {chunk_id, content, distance, metadata} dicts, closest first.
    """
    from src.tools.retrieval import search_memory as _impl
    try:
        return await _impl(project_id=project_id, query=query, n_results=n_results)
    except ProjectNotFoundError as exc:
        return [{"error": "project_not_found", "message": str(exc)}]


@mcp.tool()
async def get_chunk(chunk_id: str) -> dict:
    """Fetch a specific chunk by its ID without re-running a semantic query.

    Args:
        chunk_id: The chunk_id field from a previous search_codebase result.

    Returns:
        Single {chunk_id, content, distance, metadata} dict.
    """
    from src.tools.retrieval import get_chunk as _impl
    try:
        return await _impl(chunk_id=chunk_id)
    except ChunkNotFoundError as exc:
        return {"error": "chunk_not_found", "message": str(exc)}


# ---------------------------------------------------------------------------
# Memory write tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def save_memory(
    project_id: str,
    content: str,
    tags: list[str] | None = None,
) -> dict:
    """Persist something the agent learned or decided about this project.

    Saved memories survive across sessions and are searchable via search_memory.
    Use them to record architectural decisions, patterns, and notes that would
    otherwise need to be re-discovered from scratch each session.

    Args:
        project_id: The project this memory belongs to.
        content:    The text to remember.
        tags:       Optional labels for filtering (e.g. ["auth", "middleware"]).

    Returns:
        {"memory_id": str, "created_at": str}
    """
    from src.tools.memory import save_memory as _impl
    try:
        return await _impl(project_id=project_id, content=content, tags=tags)
    except ProjectNotFoundError as exc:
        return {"error": "project_not_found", "message": str(exc)}


@mcp.tool()
async def update_memory(memory_id: str, content: str) -> dict:
    """Revise a previously saved memory with new content.

    Use when you discover that something you previously saved is now out of date.

    Args:
        memory_id: ID returned by a previous save_memory call.
        content:   Updated text to store for this memory.

    Returns:
        {"memory_id": str, "updated_at": str}
    """
    from src.tools.memory import update_memory as _impl
    try:
        return await _impl(memory_id=memory_id, content=content)
    except ChunkNotFoundError as exc:
        return {"error": "memory_not_found", "message": str(exc)}


@mcp.tool()
async def delete_memory(memory_id: str) -> dict:
    """Remove a memory that is no longer accurate.

    Args:
        memory_id: ID returned by a previous save_memory call.

    Returns:
        {"memory_id": str, "deleted": True}
    """
    from src.tools.memory import delete_memory as _impl
    try:
        return await _impl(memory_id=memory_id)
    except ChunkNotFoundError as exc:
        return {"error": "memory_not_found", "message": str(exc)}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run() -> None:
    """Start the MCP server. Called by the 'codebase-memory' CLI entry point."""
    transport = os.getenv("MCP_TRANSPORT", "sse")
    port = int(os.getenv("MCP_PORT", "8080"))

    logger.info("Starting codebase-memory MCP server (transport=%s, port=%s)", transport, port)

    if transport == "sse":
        mcp.run(transport="sse", host="0.0.0.0", port=port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    run()
