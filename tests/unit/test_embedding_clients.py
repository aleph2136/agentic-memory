"""
Unit tests for the embedding client implementations.

All tests mock httpx so no real HTTP calls are made. Tests focus on:
  - Correct request shape sent to each provider
  - Correct parsing of each provider's response shape
  - Batching behaviour (multiple sub-requests for large input lists)
  - Error handling (connection failure, HTTP error status)
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.config import EmbeddingConfig
from src.exceptions import EmbeddingUnavailableError


def make_config(**overrides) -> EmbeddingConfig:
    defaults = dict(
        provider="ollama",
        url="http://localhost:11434",
        model="nomic-embed-text",
        api_key=None,
        dimensions=4,
    )
    defaults.update(overrides)
    return EmbeddingConfig(**defaults)


def fake_response(body: dict, status_code: int = 200) -> MagicMock:
    """Build a mock httpx.Response with the given body."""
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = body
    resp.text = json.dumps(body)
    if status_code >= 400:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            f"HTTP {status_code}", request=MagicMock(), response=resp
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


# ---------------------------------------------------------------------------
# OllamaEmbeddingClient
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ollama_embed_sends_correct_request():
    """OllamaEmbeddingClient should POST to /api/embed with model and input fields."""
    from src.embedding.ollama import OllamaEmbeddingClient

    config = make_config(provider="ollama")
    client = OllamaEmbeddingClient(config)

    response_body = {"embeddings": [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]}
    mock_resp = fake_response(response_body)

    with patch.object(client._http, "post", new=AsyncMock(return_value=mock_resp)) as mock_post:
        result = await client.embed(["text one", "text two"])

    mock_post.assert_called_once()
    call_kwargs = mock_post.call_args
    assert "/api/embed" in call_kwargs[0][0]
    body = call_kwargs[1]["json"]
    assert body["model"] == "nomic-embed-text"
    assert body["input"] == ["text one", "text two"]

    assert len(result) == 2
    assert result[0] == [0.1, 0.2, 0.3, 0.4]


@pytest.mark.asyncio
async def test_ollama_raises_on_connection_error():
    """OllamaEmbeddingClient should raise EmbeddingUnavailableError on connect failure."""
    from src.embedding.ollama import OllamaEmbeddingClient

    config = make_config(provider="ollama")
    client = OllamaEmbeddingClient(config)

    with patch.object(client._http, "post", new=AsyncMock(side_effect=httpx.ConnectError("refused"))):
        with pytest.raises(EmbeddingUnavailableError, match="Ollama"):
            await client.embed(["test"])


@pytest.mark.asyncio
async def test_ollama_raises_on_http_error():
    """OllamaEmbeddingClient should raise EmbeddingUnavailableError on 4xx/5xx."""
    from src.embedding.ollama import OllamaEmbeddingClient

    config = make_config(provider="ollama")
    client = OllamaEmbeddingClient(config)

    mock_resp = fake_response({"error": "not found"}, status_code=404)

    with patch.object(client._http, "post", new=AsyncMock(return_value=mock_resp)):
        with pytest.raises(EmbeddingUnavailableError):
            await client.embed(["test"])


# ---------------------------------------------------------------------------
# OpenAIEmbeddingClient
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_embed_sends_correct_request():
    """OpenAIEmbeddingClient should POST to the OpenAI endpoint with Authorization header."""
    from src.embedding.openai import OpenAIEmbeddingClient

    config = make_config(provider="openai", api_key="sk-test", model="text-embedding-3-small")
    client = OpenAIEmbeddingClient(config)

    response_body = {
        "data": [
            {"index": 0, "embedding": [0.1, 0.2, 0.3, 0.4]},
            {"index": 1, "embedding": [0.5, 0.6, 0.7, 0.8]},
        ]
    }
    mock_resp = fake_response(response_body)

    with patch.object(client._http, "post", new=AsyncMock(return_value=mock_resp)) as mock_post:
        result = await client.embed(["hello", "world"])

    call_kwargs = mock_post.call_args
    assert "openai.com" in call_kwargs[0][0]
    headers = call_kwargs[1]["headers"]
    assert headers.get("Authorization") == "Bearer sk-test"

    # Result should be ordered by index field
    assert result[0] == [0.1, 0.2, 0.3, 0.4]
    assert result[1] == [0.5, 0.6, 0.7, 0.8]


@pytest.mark.asyncio
async def test_openai_sorts_by_index():
    """Results out-of-order from OpenAI should be sorted by index field."""
    from src.embedding.openai import OpenAIEmbeddingClient

    config = make_config(provider="openai", api_key="sk-test")
    client = OpenAIEmbeddingClient(config)

    # Return index 1 before index 0 to test sorting
    response_body = {
        "data": [
            {"index": 1, "embedding": [0.5, 0.6, 0.7, 0.8]},
            {"index": 0, "embedding": [0.1, 0.2, 0.3, 0.4]},
        ]
    }
    mock_resp = fake_response(response_body)

    with patch.object(client._http, "post", new=AsyncMock(return_value=mock_resp)):
        result = await client.embed(["first", "second"])

    assert result[0] == [0.1, 0.2, 0.3, 0.4]   # index 0 should come first
    assert result[1] == [0.5, 0.6, 0.7, 0.8]


def test_openai_requires_api_key():
    """OpenAIEmbeddingClient should raise ValueError if no api_key is provided."""
    from src.embedding.openai import OpenAIEmbeddingClient

    config = make_config(provider="openai", api_key=None)
    with pytest.raises(ValueError, match="api_key"):
        OpenAIEmbeddingClient(config)


# ---------------------------------------------------------------------------
# Batching behaviour (shared across all providers)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_large_input_is_batched():
    """Input lists larger than EMBEDDING_BATCH_SIZE should be split into multiple requests."""
    from src.embedding.ollama import OllamaEmbeddingClient
    from config.defaults import EMBEDDING_BATCH_SIZE

    config = make_config(provider="ollama")
    client = OllamaEmbeddingClient(config)

    # Create more texts than one batch can hold
    num_texts = EMBEDDING_BATCH_SIZE + 10
    texts = [f"text {i}" for i in range(num_texts)]

    single_vector = [0.1, 0.2, 0.3, 0.4]
    call_count = 0

    async def mock_post(url, **kwargs):
        nonlocal call_count
        call_count += 1
        batch = kwargs["json"]["input"]
        return fake_response({"embeddings": [single_vector] * len(batch)})

    with patch.object(client._http, "post", new=mock_post):
        result = await client.embed(texts)

    assert len(result) == num_texts
    assert call_count == 2   # ceil(num_texts / EMBEDDING_BATCH_SIZE) = 2
