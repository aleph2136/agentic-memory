"""
Unit tests for src/scm/local.py.

The LocalSCMClient is the simplest SCM provider — it validates a local path
and returns it directly. Tests verify the contract rather than any network I/O.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.scm.local import LocalSCMClient
from src.exceptions import SCMError


@pytest.mark.asyncio
async def test_returns_existing_directory(tmp_path):
    """clone_to_temp should return the given path unchanged if it exists."""
    client = LocalSCMClient()
    result = await client.clone_to_temp(str(tmp_path), ref="main")
    assert result == tmp_path


@pytest.mark.asyncio
async def test_raises_for_nonexistent_path():
    """clone_to_temp should raise SCMError for a path that does not exist."""
    client = LocalSCMClient()
    with pytest.raises(SCMError, match="does not exist"):
        await client.clone_to_temp("/nonexistent/path/that/does/not/exist", ref="main")


@pytest.mark.asyncio
async def test_raises_for_file_not_directory(tmp_path):
    """clone_to_temp should raise SCMError if the path is a file, not a directory."""
    file_path = tmp_path / "myfile.txt"
    file_path.write_text("content")

    client = LocalSCMClient()
    with pytest.raises(SCMError, match="not a directory"):
        await client.clone_to_temp(str(file_path), ref="main")


@pytest.mark.asyncio
async def test_ref_is_ignored(tmp_path):
    """The ref parameter is accepted but ignored for the local provider."""
    client = LocalSCMClient()
    result = await client.clone_to_temp(str(tmp_path), ref="some-commit-sha")
    # Should succeed without error regardless of ref value
    assert result == tmp_path


@pytest.mark.asyncio
async def test_cleanup_is_noop(tmp_path):
    """cleanup should not delete the directory — that would destroy the user's code."""
    client = LocalSCMClient()
    await client.cleanup(tmp_path)

    # Directory should still exist after cleanup
    assert tmp_path.exists()
