"""
Source file chunker for the indexer.

Two chunking strategies are used depending on the file type:

1. Tree-sitter (code files: Python, TypeScript, JavaScript, Java)
   Splits at function and class definition boundaries. Each top-level
   definition becomes one chunk, preserving its full body. If a single
   definition exceeds max_chunk_size, it is split further by the sliding-
   window fallback. This approach gives retrieval results that land precisely
   on the function being searched for, not halfway through an adjacent one.

2. Sliding window (everything else: markdown, YAML, JSON, TOML, unknown)
   Splits the file into overlapping line windows of approximately max_chunk_size
   tokens. Overlap (default 20%) ensures that content near chunk boundaries
   appears in two adjacent chunks, reducing the chance of a relevant passage
   being split across a retrieval boundary.

Tree-sitter grammar loading (v0.22+ API)
-----------------------------------------
As of tree-sitter 0.22, grammar packages installed via pip expose a
`language()` function that returns a compiled Language object. The old
`Language.build_library(...)` approach no longer works. Grammars are
loaded lazily and cached at module level so parse overhead is paid once.
If a grammar import fails (e.g. the package is not installed), we fall back
to the sliding-window chunker for that language rather than crashing.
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
    symbol: Optional[str]   # function/class name, or None for sliding-window chunks
    language: str           # e.g. "python", "typescript", "text"


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------

# Maps file extensions to the language name used in chunk metadata and for
# selecting the appropriate tree-sitter grammar.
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

# Languages that tree-sitter can parse. Others fall through to the sliding window.
_TREESITTER_LANGUAGES = {"python", "typescript", "javascript", "java"}

# ---------------------------------------------------------------------------
# Grammar cache — populated lazily on first use
# ---------------------------------------------------------------------------

# Stores (Language, Parser) pairs keyed by language name.
# Using a dict avoids re-importing and re-compiling grammars on every call.
_grammar_cache: dict[str, tuple] = {}


def _get_parser(language: str):
    """Return a cached (Language, Parser) for *language*, or None if unavailable."""
    if language in _grammar_cache:
        return _grammar_cache[language]

    try:
        from tree_sitter import Language, Parser  # type: ignore

        if language == "python":
            import tree_sitter_python as ts_mod  # type: ignore
            lang = Language(ts_mod.language())
        elif language in ("typescript", "tsx"):
            import tree_sitter_typescript as ts_mod  # type: ignore
            # The typescript package exposes separate language() and language_tsx()
            lang_fn = getattr(ts_mod, "language_typescript", None) or getattr(ts_mod, "language", None)
            if lang_fn is None:
                _grammar_cache[language] = None
                return None
            lang = Language(lang_fn())
        elif language == "javascript":
            import tree_sitter_javascript as ts_mod  # type: ignore
            lang = Language(ts_mod.language())
        elif language == "java":
            import tree_sitter_java as ts_mod  # type: ignore
            lang = Language(ts_mod.language())
        else:
            _grammar_cache[language] = None
            return None

        parser = Parser(lang)
        result = (lang, parser)
        _grammar_cache[language] = result
        return result

    except (ImportError, AttributeError, Exception):
        # Grammar package not installed or incompatible version.
        # Log nothing here — the calling code falls back gracefully.
        _grammar_cache[language] = None
        return None


# ---------------------------------------------------------------------------
# AST node types that represent top-level definitions per language
# ---------------------------------------------------------------------------
# We walk the syntax tree directly rather than using tree-sitter's query API.
# The query API changed incompatibly between tree-sitter 0.22 and 0.25 — the
# Query class no longer has a matches() method in 0.25. Direct node-type
# inspection is stable across all versions.

_DEFINITION_TYPES: dict[str, set[str]] = {
    "python": {
        "function_definition",
        "class_definition",
        "decorated_definition",   # @decorator\ndef foo():
    },
    "javascript": {
        "function_declaration",
        "class_declaration",
        "method_definition",
        "generator_function_declaration",
    },
    "typescript": {
        "function_declaration",
        "class_declaration",
        "method_definition",
        "interface_declaration",
        "type_alias_declaration",
        "generator_function_declaration",
    },
    "java": {
        "method_declaration",
        "class_declaration",
        "interface_declaration",
        "enum_declaration",
        "constructor_declaration",
    },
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

    if language in _TREESITTER_LANGUAGES:
        chunks = _treesitter_chunk(content, language, config)
        if chunks:
            return chunks
        # Fall through if tree-sitter produced nothing (grammar unavailable, parse error)

    return _sliding_window_chunk(content, language, config)


# ---------------------------------------------------------------------------
# Tree-sitter chunking
# ---------------------------------------------------------------------------


def _treesitter_chunk(
    content: str, language: str, config: ChunkingConfig
) -> list[Chunk]:
    """Parse *content* with tree-sitter and split at top-level definitions.

    We walk the AST directly (depth-first, top-level only) rather than using
    tree-sitter's query API. The query API's execution interface changed between
    tree-sitter 0.22 and 0.25 — `Query.matches()` was removed in 0.25. Direct
    node-type inspection via `node.type` and `node.child_by_field_name()` is
    stable across all versions we support.

    Returns an empty list if the grammar is unavailable or the file parses to
    an empty syntax tree. The caller falls back to sliding-window in that case.
    """
    grammar = _get_parser(language)
    if grammar is None:
        return []

    _ts_language, parser = grammar
    tree = parser.parse(content.encode("utf-8"))

    root = tree.root_node
    if root.child_count == 0:
        return []

    def_types = _DEFINITION_TYPES.get(language)
    if not def_types:
        return []

    # Collect all definition nodes from the top level of the tree.
    # We only look at direct children of root (plus one layer deeper for
    # Python's `decorated_definition` wrapper), not the whole subtree.
    # This avoids treating nested helper functions as top-level chunks.
    definition_nodes = _collect_top_level_definitions(root, def_types)

    if not definition_nodes:
        return []

    lines = content.splitlines(keepends=True)
    chunks: list[Chunk] = []

    for node, symbol in definition_nodes:
        start_line = node.start_point[0] + 1   # tree-sitter rows are 0-indexed
        end_line   = node.end_point[0]   + 1
        chunk_text = content[node.start_byte : node.end_byte]

        # If a single definition exceeds the chunk budget, split it further
        # rather than producing one enormous embedding.
        if _approx_tokens(chunk_text) > config.max_chunk_size:
            sub_chunks = _split_large_chunk(chunk_text, start_line, symbol, language, config)
            chunks.extend(sub_chunks)
        else:
            chunks.append(Chunk(
                content=chunk_text,
                start_line=start_line,
                end_line=end_line,
                symbol=symbol,
                language=language,
            ))

    # Fill in imports, module docstrings, and other code that sits above the
    # first definition so the full file is covered.
    if chunks:
        _fill_gaps(chunks, lines, language)

    return sorted(chunks, key=lambda c: c.start_line)


def _collect_top_level_definitions(root, def_types: set[str]) -> list[tuple]:
    """Return (node, symbol_name) pairs for top-level definitions in the AST.

    We visit only the direct children of the root node — one shallow layer —
    to avoid capturing nested functions or methods as independent top-level chunks.

    For Python's `decorated_definition` (e.g. `@property\\ndef foo(): ...`), we
    descend one level to find the actual function_definition or class_definition
    that carries the name field.
    """
    results = []

    for child in root.children:
        if child.type == "decorated_definition":
            # Unwrap: `decorated_definition` wraps a def/class with its decorators.
            # The last non-decorator child is the actual definition.
            for inner in child.children:
                if inner.type in def_types:
                    name_node = inner.child_by_field_name("name")
                    symbol = name_node.text.decode("utf-8") if name_node else None
                    results.append((child, symbol))   # use outer node for full byte range
                    break
        elif child.type in def_types:
            name_node = child.child_by_field_name("name")
            symbol = name_node.text.decode("utf-8") if name_node else None
            results.append((child, symbol))

    return results


# ---------------------------------------------------------------------------
# Sliding-window chunking (fallback)
# ---------------------------------------------------------------------------


def _sliding_window_chunk(
    content: str, language: str, config: ChunkingConfig
) -> list[Chunk]:
    """Split *content* into overlapping line windows.

    For markdown files, first splits at heading boundaries (## or #) to keep
    sections together, then applies the window to sections that are too large.
    """
    if language == "markdown":
        return _markdown_chunk(content, config)

    return _line_window_chunk(content, language, config, start_offset=0)


def _markdown_chunk(content: str, config: ChunkingConfig) -> list[Chunk]:
    """Split markdown at heading boundaries, then apply window if sections are large."""
    # Split at any ATX heading (# or ##, etc.)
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


def _split_large_chunk(
    text: str,
    start_line: int,
    symbol: str | None,
    language: str,
    config: ChunkingConfig,
) -> list[Chunk]:
    """Split an oversized definition into sliding-window sub-chunks."""
    sub = _line_window_chunk(text, language, config, start_offset=start_line - 1)
    # Preserve the symbol on the first sub-chunk so retrieval still surfaces the name.
    if sub:
        sub[0] = Chunk(
            content=sub[0].content,
            start_line=sub[0].start_line,
            end_line=sub[0].end_line,
            symbol=symbol,
            language=language,
        )
    return sub


def _fill_gaps(chunks: list[Chunk], lines: list[str], language: str) -> None:
    """Add sliding-window chunks for file content that falls outside any definition.

    Module-level statements, imports, and comments between functions are not
    captured by the definition query. This function fills those gaps so the
    full file is covered even if not every line belongs to a named symbol.
    Currently only fills the header (lines before the first definition).
    """
    if not chunks:
        return

    first_def_start = min(c.start_line for c in chunks)
    if first_def_start <= 1:
        return

    header_text = "".join(lines[: first_def_start - 1])
    if header_text.strip():
        chunks.insert(
            0,
            Chunk(
                content=header_text,
                start_line=1,
                end_line=first_def_start - 1,
                symbol=None,
                language=language,
            ),
        )
