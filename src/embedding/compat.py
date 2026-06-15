"""
OpenAI-compatible embedding client for third-party providers.

Many local and cloud embedding providers implement OpenAI's /v1/embeddings
API format but run at a different base URL. This client handles all of them
by accepting a configurable base URL. Examples:

  LM Studio   : http://localhost:1234/v1/embeddings
  vLLM        : http://localhost:8000/v1/embeddings
  Ollama*     : http://localhost:11434/v1/embeddings  (* use OllamaClient instead)
  Anyscale    : https://api.endpoints.anyscale.com/v1/embeddings

Configure in config.yaml:
  embedding:
    provider: custom
    url: http://localhost:1234
    model: text-embedding-nomic-embed-text-v1.5
    api_key: null  # or set if required by the provider

This client is intentionally thin — it inherits all the batching and error
handling logic from OpenAIEmbeddingClient and simply swaps the base URL.
"""

from __future__ import annotations

from src.config import EmbeddingConfig
from src.embedding.openai import OpenAIEmbeddingClient


class OpenAICompatEmbeddingClient(OpenAIEmbeddingClient):
    """Embedding client for any OpenAI-compatible /v1/embeddings endpoint.

    Identical to OpenAIEmbeddingClient except the base URL comes from
    config.embedding.url rather than being hardcoded to api.openai.com.
    An API key is optional — providers that don't require auth can omit it.
    """

    def __init__(self, config: EmbeddingConfig) -> None:
        # Build a modified config that points to the custom URL.
        # We do this before calling super().__init__ so the parent class
        # sets up its HTTP client with the right base URL.
        from dataclasses import replace
        # Temporarily make api_key non-None so the parent doesn't reject it;
        # some custom providers don't need a key at all.
        patched = replace(config, api_key=config.api_key or "none")
        super().__init__(patched)

        # Override the base URL set by the parent class.
        base = config.url.rstrip("/")
        self._base_url = f"{base}/v1/embeddings"

        # If no API key was configured, remove the Authorization header
        # rather than sending "Bearer none" to providers that don't need it.
        if not config.api_key:
            self._headers.pop("Authorization", None)
