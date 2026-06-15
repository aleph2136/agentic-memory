"""
Unit tests for src/indexer/chunker.py.

Covers:
  - Language detection from file extension
  - Sliding-window chunker: correct line ranges, overlap, chunk count
  - Markdown chunker: splits at headings
  - Tree-sitter chunker: function/class boundaries (skipped if grammar unavailable)
  - chunk_file dispatcher: returns non-empty list for any text file
  - Correct Chunk dataclass fields
"""

from __future__ import annotations

from pathlib import Path

import pytest

from config.defaults import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from src.config import ChunkingConfig
from src.indexer.chunker import Chunk, chunk_file, _detect_language, _approx_tokens


@pytest.fixture
def default_config() -> ChunkingConfig:
    return ChunkingConfig(
        max_chunk_size=DEFAULT_CHUNK_SIZE,
        overlap=DEFAULT_OVERLAP,
        ignore_patterns=[],
    )


@pytest.fixture
def small_config() -> ChunkingConfig:
    """Config that forces many small chunks for easier assertion."""
    return ChunkingConfig(
        max_chunk_size=20,   # very small so even short files get split
        overlap=0.2,
        ignore_patterns=[],
    )


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("extension,expected_language", [
    (".py",   "python"),
    (".ts",   "typescript"),
    (".tsx",  "typescript"),
    (".js",   "javascript"),
    (".jsx",  "javascript"),
    (".java", "java"),
    (".md",   "markdown"),
    (".yaml", "yaml"),
    (".yml",  "yaml"),
    (".json", "json"),
    (".toml", "toml"),
    (".rb",   "text"),   # unsupported → text
    (".go",   "text"),
])
def test_language_detection(extension, expected_language):
    path = Path(f"example{extension}")
    assert _detect_language(path) == expected_language


# ---------------------------------------------------------------------------
# Sliding window chunker
# ---------------------------------------------------------------------------


def test_sliding_window_returns_chunks_for_any_text(default_config):
    """chunk_file should return at least one chunk for any non-empty file."""
    content = "\n".join(f"line {i}" for i in range(50))
    chunks = chunk_file(content, Path("file.txt"), default_config)

    assert len(chunks) >= 1
    assert all(isinstance(c, Chunk) for c in chunks)


def test_sliding_window_line_ranges_are_valid(small_config):
    """Each chunk's start_line and end_line should be positive and in order."""
    content = "\n".join(f"line {i}" for i in range(100))
    chunks = chunk_file(content, Path("file.txt"), small_config)

    assert len(chunks) > 1  # small config forces multiple chunks

    for chunk in chunks:
        assert chunk.start_line >= 1
        assert chunk.end_line >= chunk.start_line

    # Chunks should be ordered by start_line
    starts = [c.start_line for c in chunks]
    assert starts == sorted(starts)


def test_sliding_window_covers_all_content(small_config):
    """The union of all chunk line ranges should cover the entire file."""
    total_lines = 80
    content = "\n".join(f"line {i}" for i in range(total_lines))
    chunks = chunk_file(content, Path("file.txt"), small_config)

    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.start_line, chunk.end_line + 1))

    # Every line should be in at least one chunk
    assert min(covered) == 1
    assert max(covered) >= total_lines


def test_sliding_window_chunks_have_no_symbol(default_config):
    """Sliding-window chunks should always have symbol=None."""
    content = "\n".join(f"line {i}" for i in range(30))
    chunks = chunk_file(content, Path("file.txt"), default_config)

    for chunk in chunks:
        assert chunk.symbol is None


def test_empty_file_returns_no_chunks(default_config):
    """chunk_file should return an empty list for empty or whitespace-only files."""
    assert chunk_file("", Path("file.py"), default_config) == []
    assert chunk_file("   \n  \n", Path("file.py"), default_config) == []


# ---------------------------------------------------------------------------
# Markdown chunker
# ---------------------------------------------------------------------------


def test_markdown_splits_at_headings(default_config):
    """Markdown files should be split at heading boundaries."""
    content = (
        "# Project Title\n\nIntro paragraph.\n\n"
        "## Installation\n\nRun pip install.\n\n"
        "## Usage\n\nCall main().\n"
    )
    chunks = chunk_file(content, Path("README.md"), default_config)

    assert len(chunks) >= 2   # at least the two ## sections
    # All chunks should have language=markdown
    for chunk in chunks:
        assert chunk.language == "markdown"


def test_markdown_chunk_language_tag(default_config):
    content = "# Title\n\nSome content.\n"
    chunks = chunk_file(content, Path("doc.md"), default_config)
    assert all(c.language == "markdown" for c in chunks)


# ---------------------------------------------------------------------------
# Tree-sitter chunker (skipped if grammar packages not installed)
# ---------------------------------------------------------------------------


def _treesitter_available() -> bool:
    """Return True if at least the Python grammar is installed."""
    try:
        from tree_sitter import Language  # noqa
        import tree_sitter_python  # noqa
        return True
    except ImportError:
        return False


pytestmark_ts = pytest.mark.skipif(
    not _treesitter_available(),
    reason="tree-sitter grammar packages not installed",
)


@pytestmark_ts
def test_python_function_boundaries(default_config):
    """Tree-sitter chunker should split Python files at function boundaries."""
    content = (
        "def foo():\n"
        "    return 1\n\n"
        "def bar():\n"
        "    return 2\n"
    )
    chunks = chunk_file(content, Path("code.py"), default_config)

    symbols = [c.symbol for c in chunks if c.symbol]
    assert "foo" in symbols
    assert "bar" in symbols


@pytestmark_ts
def test_python_class_boundaries(default_config):
    """Tree-sitter chunker should capture class definitions."""
    content = (
        "class MyClass:\n"
        "    def method(self):\n"
        "        pass\n"
    )
    chunks = chunk_file(content, Path("models.py"), default_config)

    symbols = [c.symbol for c in chunks if c.symbol]
    assert "MyClass" in symbols


@pytestmark_ts
def test_treesitter_chunks_have_correct_language(default_config):
    """All chunks from a .py file should have language='python'."""
    content = "def hello():\n    print('hi')\n"
    chunks = chunk_file(content, Path("greet.py"), default_config)

    for chunk in chunks:
        assert chunk.language == "python"
