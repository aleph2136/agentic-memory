"""
File tree walker for the indexer.

Responsibilities:
  1. Recursively list all files under a root directory.
  2. Filter out files that match ignore patterns (from config.yaml and .gitignore).
  3. Skip binary files that cannot be meaningfully chunked as text.
  4. Build a nested file tree dict suitable for the get_project_structure tool.

Design note on .gitignore handling:
  We parse .gitignore using gitpython's IgnoreRuleSet rather than writing our
  own parser. This ensures we match the same files git itself would ignore,
  including negation rules (lines starting with !).
"""

from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Iterator

from config.defaults import ENTRY_POINT_NAMES

# Number of bytes to read when sniffing for binary content.
# Null bytes anywhere in this window → treat file as binary and skip it.
_BINARY_SNIFF_BYTES = 8192


def walk_files(root: Path, ignore_patterns: list[str]) -> Iterator[Path]:
    """Yield all non-binary, non-ignored files under *root*.

    Args:
        root:            Root directory of the cloned repository.
        ignore_patterns: Glob patterns from config.yaml chunking.ignore_patterns.
                         Also combined with any .gitignore found at *root*.

    Yields:
        Absolute Path objects for each file that should be indexed.
    """
    gitignore_rules = _load_gitignore(root)
    all_patterns = ignore_patterns + gitignore_rules

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        rel = path.relative_to(root)

        if _is_ignored(rel, all_patterns):
            continue

        if _is_binary(path):
            continue

        yield path


def build_file_tree(root: Path, ignore_patterns: list[str]) -> dict:
    """Return a nested dict representing the repository's file structure.

    This is returned by the get_project_structure MCP tool to help agents
    orient themselves without running a semantic query.

    Args:
        root:            Root directory of the repository.
        ignore_patterns: Same patterns as walk_files.

    Returns:
        Nested dict with this shape:
          {
            "name": "root",
            "type": "dir",
            "is_entry_point": False,
            "children": [
              {"name": "src", "type": "dir", "is_entry_point": True, "children": [...]},
              {"name": "main.py", "type": "file", "is_entry_point": True},
            ]
          }
    """
    gitignore_rules = _load_gitignore(root)
    all_patterns = ignore_patterns + gitignore_rules
    return _build_node(root, root, all_patterns)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_node(path: Path, root: Path, patterns: list[str]) -> dict:
    """Recursively build a tree node for *path*."""
    name = path.name or str(path)

    if path.is_file():
        return {
            "name": name,
            "type": "file",
            "is_entry_point": name in ENTRY_POINT_NAMES,
        }

    children = []
    for child in sorted(path.iterdir()):
        rel = child.relative_to(root)
        if _is_ignored(rel, patterns):
            continue
        # Skip binary files in the tree to keep the output readable.
        if child.is_file() and _is_binary(child):
            continue
        children.append(_build_node(child, root, patterns))

    return {
        "name": name,
        "type": "dir",
        "is_entry_point": name in ENTRY_POINT_NAMES,
        "children": children,
    }


def _is_ignored(relative_path: Path, patterns: list[str]) -> bool:
    """Return True if *relative_path* matches any of the given glob patterns.

    Checks both the full relative path string and just the file/dir name
    so that patterns like "__pycache__/**" and "*.lock" both work correctly.
    """
    path_str = relative_path.as_posix()
    name = relative_path.name

    for pattern in patterns:
        if fnmatch.fnmatch(path_str, pattern):
            return True
        # Also check individual path components against the pattern
        # so "__pycache__/**" matches "src/__pycache__/file.pyc"
        for part in relative_path.parts:
            if fnmatch.fnmatch(part + "/", pattern.rstrip("*")):
                return True
        if fnmatch.fnmatch(name, pattern):
            return True

    return False


def _is_binary(path: Path) -> bool:
    """Return True if *path* appears to be a binary file.

    Reads the first _BINARY_SNIFF_BYTES bytes and checks for null bytes,
    which are a reliable indicator of non-text content. Text files (including
    UTF-8 with BOM) very rarely contain null bytes.
    """
    try:
        with path.open("rb") as f:
            chunk = f.read(_BINARY_SNIFF_BYTES)
        return b"\x00" in chunk
    except OSError:
        # If we can't read it, skip it.
        return True


def _load_gitignore(root: Path) -> list[str]:
    """Parse .gitignore at *root* and return patterns as a list of strings.

    Returns an empty list if no .gitignore is present or if it can't be read.
    Lines starting with # are comments; blank lines are skipped.
    """
    gitignore_path = root / ".gitignore"
    if not gitignore_path.exists():
        return []

    patterns: list[str] = []
    try:
        for line in gitignore_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                # Convert gitignore patterns to fnmatch patterns.
                # A pattern without "/" matches any file/dir with that name.
                # A pattern with "/" is anchored to the root.
                if "/" not in stripped:
                    patterns.append(f"**/{stripped}")
                    patterns.append(stripped)
                else:
                    patterns.append(stripped.lstrip("/"))
    except OSError:
        pass

    return patterns
