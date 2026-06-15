"""
Project management tool handlers.

These are the tools an agent (or user) calls to set up and manage projects:

  register_project    — first-time setup: index a repo and record it
  reindex_project     — refresh the index after code changes
  list_projects       — see all registered projects
  get_project_status  — detailed info for one project
  get_project_structure — file tree without running a semantic query

Project registry
----------------
Project metadata (name, repo, ref, timestamps, etc.) is stored in a special
ChromaDB collection named "_registry". Each project's metadata is stored as
a document with its project_id as the document ID. This avoids introducing
a second storage dependency (SQLite, Redis, etc.) just for a key-value store.

Chroma's document storage (without embeddings) is used for the registry.
"""

from __future__ import annotations

from datetime import datetime, timezone

from slugify import slugify

from src.config import get_config
from src.embedding.client import get_client as get_embedding_client
from src.exceptions import ProjectAlreadyExistsError, ProjectNotFoundError
from src.indexer.pipeline import run_index_pipeline
from src.indexer.walker import build_file_tree
from src.scm.client import get_client as get_scm_client
from src.store.chroma import REGISTRY_COLLECTION, get_store


def _now_iso() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


async def register_project(
    name: str,
    repo: str,
    description: str | None = None,
    ref: str = "main",
) -> dict:
    """Register a new project and immediately run a full index.

    This is the one-time setup step. Call it once per project; use
    reindex_project for subsequent updates.

    Args:
        name:        Human-readable project name. Slugified to produce project_id.
        repo:        Repository identifier for the configured SCM provider.
                     For GitHub/GitLab/Bitbucket: "owner/repo-name"
                     For local: absolute filesystem path
        description: Optional description stored in the registry.
        ref:         Branch, tag, or commit SHA to index (default: "main").

    Returns:
        {"project_id": str, "indexed": int, "skipped": int, "chunks_stored": int}

    Raises:
        ProjectAlreadyExistsError: If a project with the same slug already exists.
    """
    config = get_config()
    store = get_store()

    project_id = slugify(name)
    if not project_id:
        project_id = "project"

    # Check for an existing project with this ID before starting the index.
    registry = await store.get_or_create_collection(REGISTRY_COLLECTION)
    existing = await store.get(registry, ids=[project_id])
    if existing["ids"]:
        raise ProjectAlreadyExistsError(project_id)

    scm_client = get_scm_client()
    embedding_client = get_embedding_client()

    # Run the full index pipeline. This is the expensive part.
    summary = await run_index_pipeline(
        project_id=project_id,
        repo=repo,
        ref=ref,
        scm_client=scm_client,
        embedding_client=embedding_client,
        store=store,
        config=config,
    )

    # Record the project in the registry now that indexing succeeded.
    now = _now_iso()
    await store.upsert(
        collection=registry,
        ids=[project_id],
        documents=[name],
        metadatas=[{
            "name": name,
            "repo": repo,
            "ref": ref,
            "description": description or "",
            "scm_provider": config.scm.provider,
            "embedding_model": config.embedding.model,
            "last_indexed_at": now,
            "created_at": now,
        }],
    )

    return {
        "project_id": project_id,
        "indexed": summary["indexed"],
        "skipped": summary["skipped"],
        "chunks_stored": summary["chunks_stored"],
    }


async def reindex_project(
    project_id: str,
    ref: str | None = None,
) -> dict:
    """Re-index an existing project against its repository.

    Only changed files are re-embedded; unchanged files (same SHA-256 hash)
    are skipped. This makes reindexing fast even on large repositories.

    Args:
        project_id: The project_id returned by register_project.
        ref:        Branch/tag/commit to index. Defaults to the ref used at registration.

    Returns:
        {"project_id": str, "indexed": int, "skipped": int, "chunks_stored": int}

    Raises:
        ProjectNotFoundError: If *project_id* does not exist in the registry.
    """
    config = get_config()
    store = get_store()

    registry = await store.get_or_create_collection(REGISTRY_COLLECTION)
    result = await store.get(registry, ids=[project_id])

    if not result["ids"]:
        raise ProjectNotFoundError(project_id)

    meta = result["metadatas"][0]
    repo = meta["repo"]
    index_ref = ref or meta["ref"]

    scm_client = get_scm_client()
    embedding_client = get_embedding_client()

    summary = await run_index_pipeline(
        project_id=project_id,
        repo=repo,
        ref=index_ref,
        scm_client=scm_client,
        embedding_client=embedding_client,
        store=store,
        config=config,
    )

    # Update last_indexed_at in the registry.
    now = _now_iso()
    await store.upsert(
        collection=registry,
        ids=[project_id],
        documents=[meta.get("name", project_id)],
        metadatas=[{**meta, "last_indexed_at": now, "ref": index_ref}],
    )

    return {
        "project_id": project_id,
        "indexed": summary["indexed"],
        "skipped": summary["skipped"],
        "chunks_stored": summary["chunks_stored"],
    }


async def list_projects() -> list[dict]:
    """Return all registered projects with summary metadata.

    Returns:
        List of project dicts, each containing:
          project_id, name, repo, ref, last_indexed_at, description,
          code_chunks, memory_chunks
    """
    store = get_store()

    registry = await store.get_or_create_collection(REGISTRY_COLLECTION)
    result = await store.get(registry)

    if not result["ids"]:
        return []

    projects = []
    for project_id, meta in zip(result["ids"], result["metadatas"]):
        code_chunks = await _count_chunks(store, project_id, "_code")
        memory_chunks = await _count_chunks(store, project_id, "_memory")

        projects.append({
            "project_id": project_id,
            "name": meta.get("name", project_id),
            "repo": meta.get("repo", ""),
            "ref": meta.get("ref", ""),
            "description": meta.get("description", ""),
            "last_indexed_at": meta.get("last_indexed_at", ""),
            "code_chunks": code_chunks,
            "memory_chunks": memory_chunks,
        })

    return projects


async def get_project_status(project_id: str) -> dict:
    """Return detailed status for a single project.

    Returns all fields from list_projects plus scm_provider and embedding_model.

    Raises:
        ProjectNotFoundError: If *project_id* does not exist.
    """
    store = get_store()

    registry = await store.get_or_create_collection(REGISTRY_COLLECTION)
    result = await store.get(registry, ids=[project_id])

    if not result["ids"]:
        raise ProjectNotFoundError(project_id)

    meta = result["metadatas"][0]
    code_chunks = await _count_chunks(store, project_id, "_code")
    memory_chunks = await _count_chunks(store, project_id, "_memory")

    return {
        "project_id": project_id,
        "name": meta.get("name", project_id),
        "repo": meta.get("repo", ""),
        "ref": meta.get("ref", ""),
        "description": meta.get("description", ""),
        "last_indexed_at": meta.get("last_indexed_at", ""),
        "created_at": meta.get("created_at", ""),
        "scm_provider": meta.get("scm_provider", ""),
        "embedding_model": meta.get("embedding_model", ""),
        "code_chunks": code_chunks,
        "memory_chunks": memory_chunks,
    }


async def get_project_structure(project_id: str) -> dict:
    """Return a lightweight file tree for *project_id*.

    Performs a fresh shallow clone of the repository to build the tree from
    the current state (not the indexed state). Entry-point files and directories
    (main.py, src/, index.ts, etc.) are flagged for quick orientation.

    Args:
        project_id: The project_id returned by register_project.

    Returns:
        Nested dict representing the directory tree.

    Raises:
        ProjectNotFoundError: If *project_id* does not exist.
    """
    config = get_config()
    store = get_store()

    registry = await store.get_or_create_collection(REGISTRY_COLLECTION)
    result = await store.get(registry, ids=[project_id])

    if not result["ids"]:
        raise ProjectNotFoundError(project_id)

    meta = result["metadatas"][0]
    repo = meta["repo"]
    ref = meta["ref"]

    scm_client = get_scm_client()
    temp_path = await scm_client.clone_to_temp(repo, ref)

    try:
        tree = build_file_tree(temp_path, config.chunking.ignore_patterns)
    finally:
        await scm_client.cleanup(temp_path)

    # Replace the temp directory name with the project name so the tree root
    # looks like the project, not an opaque temp path.
    tree["name"] = meta.get("name", project_id)

    return tree


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


async def _count_chunks(store, project_id: str, suffix: str) -> int:
    """Return the number of documents in the '{project_id}{suffix}' collection.

    Returns 0 if the collection doesn't exist yet rather than raising.
    """
    try:
        collection = await store.get_or_create_collection(
            name=f"{project_id}{suffix}"
        )
        return await store.count(collection)
    except Exception:
        return 0
