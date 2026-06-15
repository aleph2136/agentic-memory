"""
Unit tests for src/indexer/walker.py.

Covers:
  - Basic file discovery
  - Ignore pattern filtering (fnmatch globs)
  - .gitignore parsing and application
  - Binary file detection and skipping
  - File tree building (build_file_tree)
  - Entry-point flagging
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.indexer.walker import build_file_tree, walk_files


def make_tree(tmp_path: Path, files: dict[str, bytes | str]) -> None:
    """Create files described by *files* under *tmp_path*.

    Keys are relative paths; values are content (str or bytes).
    """
    for rel_path, content in files.items():
        full = tmp_path / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            full.write_bytes(content)
        else:
            full.write_text(content)


# ---------------------------------------------------------------------------
# walk_files — basic discovery
# ---------------------------------------------------------------------------


def test_finds_all_text_files(tmp_path):
    """walk_files should yield all non-binary files when no patterns match."""
    make_tree(tmp_path, {
        "main.py": "print('hello')",
        "src/auth.py": "def auth(): pass",
        "README.md": "# Readme",
    })

    found = {p.relative_to(tmp_path).as_posix() for p in walk_files(tmp_path, [])}

    assert "main.py" in found
    assert "src/auth.py" in found
    assert "README.md" in found


def test_ignores_pattern_matches(tmp_path):
    """Files matching ignore patterns should not be yielded."""
    make_tree(tmp_path, {
        "main.py": "code",
        "node_modules/dep.js": "code",
        "dist/bundle.js": "code",
        "__pycache__/main.cpython.pyc": "bytecode",
    })

    patterns = ["node_modules/**", "dist/**", "__pycache__/**"]
    found = {p.relative_to(tmp_path).as_posix() for p in walk_files(tmp_path, patterns)}

    assert "main.py" in found
    assert not any("node_modules" in f for f in found)
    assert not any("dist" in f for f in found)
    assert not any("__pycache__" in f for f in found)


def test_ignores_lock_files(tmp_path):
    """*.lock glob should exclude lock files."""
    make_tree(tmp_path, {
        "package-lock.json": "{}",
        "yarn.lock": "yarn",
        "main.py": "code",
    })

    found = {p.relative_to(tmp_path).as_posix() for p in walk_files(tmp_path, ["*.lock"])}

    assert "main.py" in found
    assert "yarn.lock" not in found
    # package-lock.json doesn't end with .lock as a glob match at filename level,
    # but it matches the *.lock pattern in the path; behaviour depends on implementation
    # — this assertion documents current behaviour rather than mandating it.


def test_skips_binary_files(tmp_path):
    """Files containing null bytes should be treated as binary and skipped."""
    make_tree(tmp_path, {
        "image.png": b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",  # PNG magic bytes + null
        "data.bin": b"\x00\x01\x02\x03",
        "text.py": "print('hello')",
    })

    found = {p.relative_to(tmp_path).as_posix() for p in walk_files(tmp_path, [])}

    assert "text.py" in found
    assert "image.png" not in found
    assert "data.bin" not in found


def test_applies_gitignore(tmp_path):
    """walk_files should respect .gitignore patterns at the repo root."""
    make_tree(tmp_path, {
        ".gitignore": "*.log\nbuild/\n",
        "app.py": "code",
        "error.log": "log data",
        "build/output.js": "js",
    })

    found = {p.relative_to(tmp_path).as_posix() for p in walk_files(tmp_path, [])}

    assert "app.py" in found
    assert "error.log" not in found
    assert "build/output.js" not in found


# ---------------------------------------------------------------------------
# build_file_tree
# ---------------------------------------------------------------------------


def test_file_tree_structure(tmp_path):
    """build_file_tree should return a nested dict with correct type fields."""
    make_tree(tmp_path, {
        "main.py": "code",
        "src/server.py": "code",
    })

    tree = build_file_tree(tmp_path, [])

    assert tree["type"] == "dir"
    assert "children" in tree

    names = {child["name"] for child in tree["children"]}
    assert "main.py" in names
    assert "src" in names


def test_entry_points_flagged(tmp_path):
    """Known entry-point filenames should have is_entry_point=True."""
    make_tree(tmp_path, {
        "main.py": "code",
        "helper.py": "code",
    })

    tree = build_file_tree(tmp_path, [])

    child_by_name = {c["name"]: c for c in tree["children"]}

    assert child_by_name["main.py"]["is_entry_point"] is True
    assert child_by_name["helper.py"]["is_entry_point"] is False


def test_tree_excludes_ignored(tmp_path):
    """Ignored directories should not appear in the file tree."""
    make_tree(tmp_path, {
        "main.py": "code",
        "node_modules/dep.js": "code",
    })

    tree = build_file_tree(tmp_path, ["node_modules/**"])

    names = {c["name"] for c in tree["children"]}
    assert "main.py" in names
    assert "node_modules" not in names
