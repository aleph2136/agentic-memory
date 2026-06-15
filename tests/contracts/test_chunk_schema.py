"""
Contract tests for chunk and memory metadata schemas.

These tests enforce the schemas defined in SPEC.md. A schema violation here
means a client (coding agent) may receive results with missing or wrongly-typed
fields and produce incorrect behaviour based on them.

Each test validates the schema on real output from the pipeline/tools, not on
hand-crafted fixtures, so schema regressions are caught by the same code path
that agents use.
"""

from __future__ import annotations

import pytest

from src.tools.projects import register_project
from src.tools.memory import save_memory
from src.tools.retrieval import search_codebase, search_memory

# ---------------------------------------------------------------------------
# Schema definitions (from SPEC.md)
# ---------------------------------------------------------------------------

# Fields that every code chunk metadata dict must contain.
# The value is the expected Python type (or tuple of types for union).
CHUNK_METADATA_SCHEMA: dict[str, type | tuple] = {
    "relative_path": str,
    "repo": str,
    "ref": str,
    "start_line": int,
    "end_line": int,
    "symbol": (str, type(None)),   # str or None
    "language": str,
    "file_hash": str,
    "indexed_at": str,
}

MEMORY_METADATA_SCHEMA: dict[str, type | tuple] = {
    "project_id": str,
    "tags": list,
    "created_at": str,
    "updated_at": str,
}


def validate_schema(metadata: dict, schema: dict, context: str = "") -> None:
    """Assert that *metadata* satisfies *schema*.

    Args:
        metadata: The dict to validate.
        schema:   Mapping of field_name → expected type(s).
        context:  String for error messages (e.g. "chunk_id=xyz").

    Raises:
        AssertionError: If any required field is missing or has the wrong type.
    """
    for field, expected_type in schema.items():
        assert field in metadata, (
            f"[{context}] Required field '{field}' is missing from metadata. "
            f"Got fields: {list(metadata.keys())}"
        )
        value = metadata[field]
        assert isinstance(value, expected_type), (
            f"[{context}] Field '{field}' has wrong type. "
            f"Expected {expected_type}, got {type(value).__name__} = {value!r}"
        )


# ---------------------------------------------------------------------------
# Code chunk schema
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_code_chunk_metadata_schema(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """Every search_codebase result must satisfy CHUNK_METADATA_SCHEMA."""
    result = await register_project(
        name="Schema Test",
        repo="owner/repo",
        ref="main",
    )
    project_id = result["project_id"]

    results = await search_codebase(project_id=project_id, query="function")
    assert results, "Need at least one chunk to validate schema"

    for item in results:
        validate_schema(
            metadata=item["metadata"],
            schema=CHUNK_METADATA_SCHEMA,
            context=f"chunk_id={item['chunk_id']}",
        )


@pytest.mark.asyncio
async def test_code_chunk_result_shape(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """Every search_codebase result must have chunk_id, content, distance, metadata."""
    result = await register_project(
        name="Shape Test",
        repo="owner/repo",
        ref="main",
    )
    project_id = result["project_id"]

    results = await search_codebase(project_id=project_id, query="code")
    assert results

    for item in results:
        assert isinstance(item["chunk_id"], str)
        assert isinstance(item["content"], str)
        assert isinstance(item["distance"], float)
        assert isinstance(item["metadata"], dict)


@pytest.mark.asyncio
async def test_symbol_field_is_str_or_none(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """The symbol field must be str or None — never absent, never other types."""
    result = await register_project(
        name="Symbol Test",
        repo="owner/repo",
        ref="main",
    )
    project_id = result["project_id"]

    results = await search_codebase(project_id=project_id, query="function")

    for item in results:
        symbol = item["metadata"]["symbol"]
        assert symbol is None or isinstance(symbol, str), (
            f"symbol must be str or None, got {type(symbol).__name__}: {symbol!r}"
        )


# ---------------------------------------------------------------------------
# Memory schema
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_metadata_schema(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """Every search_memory result must satisfy MEMORY_METADATA_SCHEMA."""
    from src.store.chroma import REGISTRY_COLLECTION

    # Register project
    result = await register_project(
        name="Memory Schema",
        repo="owner/repo",
        ref="main",
    )
    project_id = result["project_id"]

    await save_memory(
        project_id=project_id,
        content="Use async/await throughout the codebase.",
        tags=["style", "async"],
    )

    results = await search_memory(project_id=project_id, query="async")
    assert results, "Need at least one memory to validate schema"

    for item in results:
        validate_schema(
            metadata=item["metadata"],
            schema=MEMORY_METADATA_SCHEMA,
            context=f"memory_id={item['chunk_id']}",
        )


@pytest.mark.asyncio
async def test_memory_tags_is_list_not_string(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """Tags must be returned as a Python list, not as the JSON string stored in Chroma."""
    result = await register_project(
        name="Tags Test",
        repo="owner/repo",
        ref="main",
    )
    project_id = result["project_id"]

    await save_memory(
        project_id=project_id,
        content="Database uses PostgreSQL.",
        tags=["database", "postgres"],
    )

    results = await search_memory(project_id=project_id, query="database")
    assert results

    tags = results[0]["metadata"]["tags"]
    assert isinstance(tags, list), f"Expected list, got {type(tags).__name__}: {tags!r}"
    assert "database" in tags
    assert "postgres" in tags


# ---------------------------------------------------------------------------
# Tool return contract tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_register_project_return_contract(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """register_project must return project_id, indexed, skipped, chunks_stored."""
    result = await register_project(
        name="Contract Test",
        repo="owner/repo",
        ref="main",
    )

    assert isinstance(result["project_id"], str)
    assert isinstance(result["indexed"], int)
    assert isinstance(result["skipped"], int)
    assert isinstance(result["chunks_stored"], int)


@pytest.mark.asyncio
async def test_save_memory_return_contract(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """save_memory must return memory_id (str) and created_at (str)."""
    await register_project(name="Mem Contract", repo="owner/repo", ref="main")

    result = await save_memory(project_id="mem-contract", content="test")

    assert isinstance(result["memory_id"], str)
    assert isinstance(result["created_at"], str)
    assert len(result["created_at"]) > 0   # non-empty ISO timestamp
