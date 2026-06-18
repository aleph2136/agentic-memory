"""
Source file chunker for the indexer.

All files are chunked using a sliding window strategy: the file is split into
overlapping line windows of approximately max_chunk_size tokens. Overlap
(default 20%) ensures that content near chunk boundaries appears in two
adjacent chunks, reducing the chance of a relevant passage being split across
a retrieval boundary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.config import ChunkingConfig

# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """One indexable piece of a source file."""

    content: str
    start_line: int         # 1-indexed, inclusive
    end_line: int           # 1-indexed, inclusive
    symbol: Optional[str]   # always None; kept for schema compatibility with pipeline
    language: str           # e.g. "python", "typescript", "text"


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------

# Maps file extensions to the language name used in chunk metadata.
_EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py":   "python",
    ".ts":   "typescript",
    ".tsx":  "typescript",
    ".js":   "javascript",
    ".jsx":  "javascript",
    ".java": "java",
    ".md":   "markdown",
    ".yaml": "yaml",
    ".yml":  "yaml",
    ".json": "json",
    ".toml": "toml",
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def chunk_file(content: str, path: Path, config: ChunkingConfig) -> list[Chunk]:
    """Split *content* into a list of Chunk objects ready for embedding.

    Args:
        content: Full text content of the file.
        path:    File path (used for language detection only).
        config:  Chunking configuration (size, overlap).

    Returns:
        Ordered list of Chunk objects covering the file's content.
        Never returns an empty list for a non-empty file.
    """
    if not content.strip():
        return []

    language = _detect_language(path)
    return _sliding_window_chunk(content, language, config)


# ---------------------------------------------------------------------------
# Sliding-window chunking
# ---------------------------------------------------------------------------


def _sliding_window_chunk(
    content: str, language: str, config: ChunkingConfig
) -> list[Chunk]:
    """Split *content* into overlapping line windows.

    For markdown files, first splits at heading boundaries to keep sections
    together, then applies the window to sections that are too large.
    """
    if language == "markdown":
        return _markdown_chunk(content, config)

    return _line_window_chunk(content, language, config, start_offset=0)


def _markdown_chunk(content: str, config: ChunkingConfig) -> list[Chunk]:
    """Split markdown at heading boundaries, then apply window if sections are large."""
    sections = re.split(r"(?m)^(?=#{1,6} )", content)
    chunks: list[Chunk] = []
    line_offset = 0

    for section in sections:
        if not section.strip():
            line_offset += section.count("\n")
            continue

        if _approx_tokens(section) <= config.max_chunk_size:
            lines = section.splitlines()
            chunks.append(Chunk(
                content=section,
                start_line=line_offset + 1,
                end_line=line_offset + len(lines),
                symbol=None,
                language="markdown",
            ))
        else:
            chunks.extend(
                _line_window_chunk(section, "markdown", config, start_offset=line_offset)
            )

        line_offset += section.count("\n")

    return chunks


def _line_window_chunk(
    content: str,
    language: str,
    config: ChunkingConfig,
    start_offset: int = 0,
) -> list[Chunk]:
    """Generic sliding-window chunker: split *content* into overlapping line windows."""
    lines = content.splitlines(keepends=True)
    if not lines:
        return []

    # Approximate lines per chunk based on average line length.
    # This is intentionally rough — exact token counting would require a tokeniser.
    avg_line_length = max(1, sum(len(l) for l in lines) / len(lines))
    chars_per_chunk = config.max_chunk_size * 4  # 1 token ≈ 4 chars
    lines_per_chunk = max(1, int(chars_per_chunk / avg_line_length))
    overlap_lines = max(1, int(lines_per_chunk * config.overlap))
    step = max(1, lines_per_chunk - overlap_lines)

    chunks: list[Chunk] = []
    i = 0

    while i < len(lines):
        window = lines[i : i + lines_per_chunk]
        chunk_text = "".join(window)
        start_line = start_offset + i + 1
        end_line = start_offset + i + len(window)

        chunks.append(Chunk(
            content=chunk_text,
            start_line=start_line,
            end_line=end_line,
            symbol=None,
            language=language,
        ))

        i += step

    return chunks


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _detect_language(path: Path) -> str:
    """Return the language name for *path* based on file extension."""
    return _EXTENSION_TO_LANGUAGE.get(path.suffix.lower(), "text")


def _approx_tokens(text: str) -> int:
    """Estimate the number of tokens in *text* (1 token ≈ 4 characters)."""
    return len(text) // 4
