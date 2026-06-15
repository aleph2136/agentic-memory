"""
Integration tests for project management tool handlers (src/tools/projects.py).

Covers:
  - register_project: creates registry entry, runs pipeline, returns summary
  - register_project: collision detection (duplicate project_id)
  - reindex_project: runs pipeline again, skips unchanged files
  - list_projects: returns all projects with correct fields
  - get_project_status: returns detail for a single project
  - get_project_structure: returns a nested file tree
  - Error paths: ProjectNotFoundError, ProjectAlreadyExistsError
"""

from __future__ import annotations

import pytest

from src.exceptions import ProjectAlreadyExistsError, ProjectNotFoundError
from src.tools.projects import (
    get_project_status,
    get_project_structure,
    list_projects,
    register_project,
    reindex_project,
)


@pytest.mark.asyncio
async def test_register_project_returns_summary(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """register_project should return project_id and index summary fields."""
    result = await register_project(
        name="My API",
        repo="owner/api",
        ref="main",
    )

    assert result["project_id"] == "my-api"
    assert "indexed" in result
    assert "skipped" in result
    assert "chunks_stored" in result
    assert result["indexed"] >= 0
    assert result["chunks_stored"] >= 0


@pytest.mark.asyncio
async def test_register_project_creates_registry_entry(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """register_project should add the project to the registry collection."""
    from src.store.chroma import REGISTRY_COLLECTION

    await register_project(name="Test Repo", repo="owner/test", ref="main")

    registry = await chroma_store.get_or_create_collection(REGISTRY_COLLECTION)
    result = await chroma_store.get(registry, ids=["test-repo"])

    assert result["ids"] == ["test-repo"]
    meta = result["metadatas"][0]
    assert meta["name"] == "Test Repo"
    assert meta["repo"] == "owner/test"
    assert meta["ref"] == "main"


@pytest.mark.asyncio
async def test_register_project_raises_on_duplicate(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """Registering the same project name twice should raise ProjectAlreadyExistsError."""
    await register_project(name="Duplicate", repo="owner/repo", ref="main")

    with pytest.raises(ProjectAlreadyExistsError):
        await register_project(name="Duplicate", repo="owner/other", ref="main")


@pytest.mark.asyncio
async def test_reindex_project_runs_pipeline(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """reindex_project should run the pipeline and return a summary."""
    await register_project(name="My Repo", repo="owner/repo", ref="main")
    # Reset SCM clone tracking
    fake_scm_client.clone_calls.clear()

    result = await reindex_project(project_id="my-repo")

    assert "indexed" in result
    assert "skipped" in result
    assert "chunks_stored" in result
    # SCM was cloned again for the re-index
    assert len(fake_scm_client.clone_calls) >= 1


@pytest.mark.asyncio
async def test_reindex_project_raises_for_unknown_id(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """reindex_project should raise ProjectNotFoundError for an unknown project_id."""
    with pytest.raises(ProjectNotFoundError):
        await reindex_project(project_id="does-not-exist")


@pytest.mark.asyncio
async def test_list_projects_returns_all(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """list_projects should return all registered projects."""
    await register_project(name="Project A", repo="owner/a", ref="main")
    await register_project(name="Project B", repo="owner/b", ref="develop")

    projects = await list_projects()

    assert len(projects) == 2
    ids = {p["project_id"] for p in projects}
    assert "project-a" in ids
    assert "project-b" in ids


@pytest.mark.asyncio
async def test_list_projects_has_required_fields(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """Every entry in list_projects should have the required fields."""
    await register_project(name="Field Test", repo="owner/repo", ref="main")

    projects = await list_projects()
    assert len(projects) == 1

    project = projects[0]
    required_fields = {"project_id", "name", "repo", "ref", "last_indexed_at", "code_chunks", "memory_chunks"}
    for field in required_fields:
        assert field in project, f"Missing field: {field}"


@pytest.mark.asyncio
async def test_get_project_status_returns_detail(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """get_project_status should return all fields from list_projects plus extras."""
    await register_project(name="Status Test", repo="owner/repo", ref="main")

    status = await get_project_status("status-test")

    required_fields = {
        "project_id", "name", "repo", "ref", "last_indexed_at",
        "code_chunks", "memory_chunks", "scm_provider", "embedding_model",
    }
    for field in required_fields:
        assert field in status, f"Missing field: {field}"

    assert status["project_id"] == "status-test"
    assert status["repo"] == "owner/repo"


@pytest.mark.asyncio
async def test_get_project_status_raises_for_unknown(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """get_project_status should raise ProjectNotFoundError for unknown projects."""
    with pytest.raises(ProjectNotFoundError):
        await get_project_status("nonexistent-project")


@pytest.mark.asyncio
async def test_get_project_structure_returns_tree(
    app_config, chroma_store, fake_embedding_client, fake_scm_client
):
    """get_project_structure should return a nested dict with name, type, children."""
    await register_project(name="Tree Test", repo="owner/repo", ref="main")

    tree = await get_project_structure("tree-test")

    assert "name" in tree
    assert "type" in tree
    assert tree["type"] == "dir"
    assert "children" in tree
    assert isinstance(tree["children"], list)
    assert len(tree["children"]) > 0
