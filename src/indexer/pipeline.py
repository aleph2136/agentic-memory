"""
Indexing pipeline — orchestrates the full walk → chunk → embed → store sequence.

This is the core of the server's functionality. When register_project or
reindex_project is called, the pipeline:

  1. Clones the repository (or reads it from a local path).
  2. Walks the file tree, applying ignore patterns.
  3. Computes a SHA-256 hash of each file's content.
  4. Skips files whose hash already exists in Chroma (unchanged files).
  5. Deletes stale chunks for files that have changed.
  6. Chunks each new/changed file using tree-sitter or the sliding-window fallback.
  7. Embeds chunks in batches via the configured embedding provider.
  8. Upserts vectors + metadata into ChromaDB.
  9. Cleans up the temp clone directory.
  10. Returns a summary: { indexed, skipped, chunks_stored }.

Chunk ID design
----------------
Every chunk is assigned a deterministic ID:
  "{project_id}:{relative_path}:{start_line}:{end_line}"

Deterministic IDs mean that re-indexing an unchanged file at the same line
positions produces the same IDs, so Chroma's upsert semantics are idempotent.
If a file changes and line numbers shift, new IDs are generated for the new
chunks, and the old chunks (with the old line numbers) are explicitly deleted
before upserting. This prevents stale chunks from persisting alongside new ones.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from src.indexer.chunker import Chunk, chunk_file
from src.indexer.walker import walk_files
from src.store.chroma import ChromaStore

if TYPE_CHECKING:
    from src.config import AppConfig
    from src.embedding.client import EmbeddingClient
    from src.scm.client import SCMClient


async def run_index_pipeline(
    project_id: str,
    repo: str,
    ref: str,
    scm_client: "SCMClient",
    embedding_client: "EmbeddingClient",
    store: ChromaStore,
    config: "AppConfig",
) -> dict[str, int]:
    """Index *repo* at *ref* and store the results in ChromaDB.

    This function is the single entry point for both register_project (full
    index) and reindex_project (incremental update). The hash-check step makes
    it naturally incremental: unchanged files are skipped automatically.

    Args:
        project_id:       Slug identifier for the project (e.g. "my-project").
        repo:             Repository identifier passed to the SCM client.
        ref:              Branch name, tag, or commit SHA to index.
        scm_client:       Configured SCM provider client.
        embedding_client: Configured embedding provider client.
        store:            ChromaStore instance connected to ChromaDB.
        config:           Full application configuration.

    Returns:
        Summary dict: {"indexed": int, "skipped": int, "chunks_stored": int}
    """
    # Acquire the code collection (creates it if this is the first index).
    code_collection = await store.get_or_create_collection(
        name=f"{project_id}_code",
        dimensions=config.embedding.dimensions,
    )

    temp_path = await scm_client.clone_to_temp(repo, ref)
    indexed = 0
    skipped = 0
    chunks_stored = 0

    try:
        files = list(walk_files(temp_path, config.chunking.ignore_patterns))

        for file_path in files:
            try:
                content_bytes = file_path.read_bytes()
            except OSError:
                continue

            file_hash = hashlib.sha256(content_bytes).hexdigest()
            relative_path = file_path.relative_to(temp_path).as_posix()

            # Check whether this file has already been indexed with the same hash.
            # We fetch any existing chunk for this relative_path, then compare
            # the stored file_hash in Python rather than in the Chroma query.
            # This avoids $and compound filters, which behave inconsistently
            # across ChromaDB client backends (HTTP vs embedded).
            existing = await store.get(
                code_collection,
                where={"relative_path": {"$eq": relative_path}},
            )
            if existing["ids"] and existing["metadatas"]:
                stored_hash = existing["metadatas"][0].get("file_hash", "")
                if stored_hash == file_hash:
                    skipped += 1
                    continue

            # Delete any stale chunks for this file path before inserting new ones.
            # This handles the case where a file changed (different hash) — old chunks
            # with the old line numbers are removed so they don't pollute search results.
            await store.delete(
                code_collection,
                where={"relative_path": {"$eq": relative_path}},
            )

            # Chunk and embed the file.
            try:
                content_text = content_bytes.decode("utf-8", errors="replace")
            except Exception:
                continue

            chunks = chunk_file(content_text, file_path, config.chunking)
            if not chunks:
                continue

            new_count = await _embed_and_upsert(
                chunks=chunks,
                project_id=project_id,
                relative_path=relative_path,
                repo=repo,
                ref=ref,
                file_hash=file_hash,
                code_collection=code_collection,
                embedding_client=embedding_client,
                store=store,
            )

            indexed += 1
            chunks_stored += new_count

    finally:
        # Always clean up the temp directory, even if an error occurred mid-index.
        await scm_client.cleanup(temp_path)

    return {"indexed": indexed, "skipped": skipped, "chunks_stored": chunks_stored}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


async def _embed_and_upsert(
    chunks: list[Chunk],
    project_id: str,
    relative_path: str,
    repo: str,
    ref: str,
    file_hash: str,
    code_collection,
    embedding_client: "EmbeddingClient",
    store: ChromaStore,
) -> int:
    """Embed *chunks* and upsert them into *code_collection*. Returns chunk count."""
    texts = [c.content for c in chunks]
    embeddings = await embedding_client.embed(texts)

    indexed_at = datetime.now(timezone.utc).isoformat()

    ids = [
        _chunk_id(project_id, relative_path, c.start_line, c.end_line)
        for c in chunks
    ]

    metadatas = [
        {
            "relative_path": relative_path,
            "repo": repo,
            "ref": ref,
            "start_line": c.start_line,
            "end_line": c.end_line,
            "symbol": c.symbol or "",  # Chroma requires str; empty string = no symbol
            "language": c.language,
            "file_hash": file_hash,
            "indexed_at": indexed_at,
        }
        for c in chunks
    ]

    await store.upsert(
        collection=code_collection,
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return len(chunks)


def _chunk_id(project_id: str, relative_path: str, start_line: int, end_line: int) -> str:
    """Build a deterministic chunk ID from its location in the repository.

    The ID encodes project, file path, and line range so that:
      - The same chunk position always produces the same ID (idempotent upserts).
      - IDs are human-readable for debugging.
      - The project_id prefix lets tool handlers know which collection owns the chunk.
    """
    # Sanitise the path: replace path separators so the ID is a single valid token.
    safe_path = relative_path.replace("/", "__").replace("\\", "__")
    return f"{project_id}:{safe_path}:{start_line}:{end_line}"
