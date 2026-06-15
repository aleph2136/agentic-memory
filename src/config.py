"""
Runtime configuration loading for codebase-memory.

Reads config.yaml, merges user values with defaults from config/defaults.py,
and exposes a typed AppConfig object to the rest of the application.

Design notes:
  - All config is represented as frozen dataclasses so callers get IDE
    autocomplete and type errors instead of silent KeyError misses.
  - The module keeps a single AppConfig instance (lazy-loaded on first call
    to get_config()). This means config is parsed once at startup and then
    shared across all async tool handlers without re-reading the file.
  - The SCM token falls back to the SCM_TOKEN environment variable so that
    users never have to store secrets in config.yaml.
  - CHROMA_HOST, CHROMA_PORT, and MCP_TRANSPORT are read from environment
    variables rather than config.yaml because they change between Docker and
    local-dev contexts, not between projects.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from config.defaults import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHROMA_HOST,
    DEFAULT_CHROMA_PORT,
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_EMBEDDING_URL,
    DEFAULT_IGNORE_PATTERNS,
    DEFAULT_MCP_TRANSPORT,
    DEFAULT_N_RESULTS,
    DEFAULT_OVERLAP,
    DEFAULT_SCM_PROVIDER,
)
from src.exceptions import ConfigError

# ---------------------------------------------------------------------------
# Typed configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingConfig:
    """Settings for the embedding provider that turns text into vectors."""

    provider: str    # "ollama" | "openai" | "custom"
    url: str         # base URL of the embedding API
    model: str       # model name passed to the provider
    api_key: str | None
    dimensions: int  # vector size; must match the model exactly


@dataclass(frozen=True)
class ChunkingConfig:
    """Settings that control how source files are split into indexable chunks."""

    max_chunk_size: int        # approximate token limit per chunk
    overlap: float             # fractional overlap between adjacent chunks
    ignore_patterns: list[str] # glob patterns for files/dirs to skip


@dataclass(frozen=True)
class SCMConfig:
    """Settings for the source-control provider used to fetch repository contents."""

    provider: str          # "github" | "gitlab" | "bitbucket" | "local"
    url: str | None        # override for self-hosted instances
    token: str | None      # personal access token (prefer SCM_TOKEN env var)


@dataclass(frozen=True)
class AppConfig:
    """Complete application configuration, assembled from config.yaml + env vars."""

    embedding: EmbeddingConfig
    chunking: ChunkingConfig
    scm: SCMConfig
    chroma_host: str         # from CHROMA_HOST env var
    chroma_port: int         # from CHROMA_PORT env var
    mcp_transport: str       # from MCP_TRANSPORT env var
    n_results: int           # default result count for search tools

# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

# Populated on the first call to get_config(). Reset by load_config() for tests.
_config: AppConfig | None = None

# Default location relative to the package root
_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_config(path: Path | None = None) -> AppConfig:
    """Parse config.yaml at *path* and store the result for get_config().

    Calling this a second time replaces the cached config — useful in tests
    that need to supply different configuration per test case.

    Args:
        path: Path to config.yaml. Defaults to config.yaml in the project root.

    Returns:
        The parsed and validated AppConfig.

    Raises:
        ConfigError: If the file cannot be read or contains invalid values.
    """
    global _config
    _config = _parse_config(path or _DEFAULT_CONFIG_PATH)
    return _config


def get_config() -> AppConfig:
    """Return the application config, loading it from disk on first call.

    This is the accessor used by all tool handlers and service modules. It
    intentionally hides whether the config was loaded eagerly at startup or
    lazily on first use — callers don't need to care.
    """
    global _config
    if _config is None:
        _config = _parse_config(_DEFAULT_CONFIG_PATH)
    return _config

# ---------------------------------------------------------------------------
# Internal parsing helpers
# ---------------------------------------------------------------------------


def _parse_config(path: Path) -> AppConfig:
    """Read *path*, merge with defaults, and return a typed AppConfig.

    Missing keys fall back to defaults so the server works with a minimal
    config.yaml (or even no config.yaml at all in a purely default setup).
    """
    raw: dict[str, Any] = {}

    if path.exists():
        try:
            with path.open() as f:
                raw = yaml.safe_load(f) or {}
        except Exception as exc:
            raise ConfigError(f"Could not read config file at {path}: {exc}") from exc

    return AppConfig(
        embedding=_parse_embedding(raw.get("embedding", {})),
        chunking=_parse_chunking(raw.get("chunking", {})),
        scm=_parse_scm(raw.get("scm", {})),
        chroma_host=os.getenv("CHROMA_HOST", DEFAULT_CHROMA_HOST),
        chroma_port=int(os.getenv("CHROMA_PORT", str(DEFAULT_CHROMA_PORT))),
        mcp_transport=os.getenv("MCP_TRANSPORT", DEFAULT_MCP_TRANSPORT),
        n_results=DEFAULT_N_RESULTS,
    )


def _parse_embedding(raw: dict[str, Any]) -> EmbeddingConfig:
    return EmbeddingConfig(
        provider=raw.get("provider", DEFAULT_EMBEDDING_PROVIDER),
        url=raw.get("url", DEFAULT_EMBEDDING_URL),
        model=raw.get("model", DEFAULT_EMBEDDING_MODEL),
        api_key=raw.get("api_key"),
        dimensions=int(raw.get("dimensions", DEFAULT_EMBEDDING_DIMENSIONS)),
    )


def _parse_chunking(raw: dict[str, Any]) -> ChunkingConfig:
    return ChunkingConfig(
        max_chunk_size=int(raw.get("max_chunk_size", DEFAULT_CHUNK_SIZE)),
        overlap=float(raw.get("overlap", DEFAULT_OVERLAP)),
        ignore_patterns=raw.get("ignore_patterns", list(DEFAULT_IGNORE_PATTERNS)),
    )


def _parse_scm(raw: dict[str, Any]) -> SCMConfig:
    # Prefer the environment variable so users never store tokens in the file.
    token = os.getenv("SCM_TOKEN") or raw.get("token")
    return SCMConfig(
        provider=raw.get("provider", DEFAULT_SCM_PROVIDER),
        url=raw.get("url"),
        token=token,
    )
