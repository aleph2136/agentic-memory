"""
Unit tests for src/config.py.

Covers:
  - Loading a complete config.yaml
  - Loading a minimal config.yaml (missing keys fall back to defaults)
  - Loading with no config.yaml (all defaults)
  - SCM_TOKEN environment variable override
  - CHROMA_HOST / CHROMA_PORT environment variable overrides
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

from src.config import load_config


def write_config(tmp_path: Path, content: str) -> Path:
    """Write *content* to a config.yaml in *tmp_path* and return its path."""
    path = tmp_path / "config.yaml"
    path.write_text(textwrap.dedent(content))
    return path


def test_load_complete_config(tmp_path):
    """A fully-specified config.yaml should produce matching AppConfig values."""
    path = write_config(tmp_path, """
        embedding:
          provider: openai
          url: https://api.openai.com/v1
          model: text-embedding-3-small
          api_key: sk-test
          dimensions: 1536
        chunking:
          max_chunk_size: 256
          overlap: 0.1
          ignore_patterns:
            - "*.pyc"
        scm:
          provider: gitlab
          url: https://gitlab.mycompany.com
          token: glpat-test
    """)

    config = load_config(path)

    assert config.embedding.provider == "openai"
    assert config.embedding.model == "text-embedding-3-small"
    assert config.embedding.api_key == "sk-test"
    assert config.embedding.dimensions == 1536

    assert config.chunking.max_chunk_size == 256
    assert config.chunking.overlap == 0.1
    assert "*.pyc" in config.chunking.ignore_patterns

    assert config.scm.provider == "gitlab"
    assert config.scm.url == "https://gitlab.mycompany.com"
    assert config.scm.token == "glpat-test"


def test_missing_keys_fall_back_to_defaults(tmp_path):
    """A config with only partial keys should fill the rest from defaults."""
    path = write_config(tmp_path, """
        embedding:
          provider: ollama
    """)

    config = load_config(path)

    # Specified value preserved
    assert config.embedding.provider == "ollama"
    # Unspecified values come from defaults
    assert config.embedding.model is not None
    assert config.embedding.dimensions > 0
    assert config.chunking.max_chunk_size > 0
    assert isinstance(config.chunking.ignore_patterns, list)
    assert len(config.chunking.ignore_patterns) > 0


def test_no_config_file_uses_all_defaults(tmp_path):
    """load_config with a non-existent path should still return a valid config."""
    config = load_config(tmp_path / "does_not_exist.yaml")

    assert config.embedding.provider is not None
    assert config.scm.provider is not None
    assert config.chunking.max_chunk_size > 0


def test_scm_token_env_var_overrides_config(tmp_path, monkeypatch):
    """SCM_TOKEN environment variable should take precedence over config.yaml token."""
    monkeypatch.setenv("SCM_TOKEN", "env-token-value")

    path = write_config(tmp_path, """
        scm:
          provider: github
          token: config-token
    """)

    config = load_config(path)

    assert config.scm.token == "env-token-value"


def test_chroma_env_vars(tmp_path, monkeypatch):
    """CHROMA_HOST and CHROMA_PORT env vars should override defaults."""
    monkeypatch.setenv("CHROMA_HOST", "my-chroma-host")
    monkeypatch.setenv("CHROMA_PORT", "9999")

    config = load_config(tmp_path / "empty.yaml")

    assert config.chroma_host == "my-chroma-host"
    assert config.chroma_port == 9999


def test_null_scm_token_stays_none(tmp_path):
    """null in YAML should be stored as Python None, not the string 'None'."""
    path = write_config(tmp_path, """
        scm:
          token: null
    """)

    # Clear the env var to avoid interference
    os.environ.pop("SCM_TOKEN", None)
    config = load_config(path)

    assert config.scm.token is None
