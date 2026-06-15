"""
Ollama embedding provider client.

Ollama runs locally and exposes an OpenAI-compatible embedding API, but its
batch endpoint differs slightly from OpenAI's — the request field is `input`
(not `inputs`) and the response field is `embeddings` (not `data[].embedding`).

API reference: https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings

Endpoint used: POST /api/embed
  Request:  { "model": "<name>", "input": ["text1", "text2", ...] }
  Response: { "embeddings": [[...], [...], ...] }

Note: Ollama also has a legacy /api/embeddings endpoint (singular) that only
accepts one string at a time. We use /api/embed (plural) for batch support.
"""

from __future__ import annotations

import httpx

from config.defaults import EMBEDDING_BATCH_SIZE
from src.config import EmbeddingConfig
from src.exceptions import EmbeddingUnavailableError


class OllamaEmbeddingClient:
    """Embeds text using a locally-running Ollama instance.

    Handles batching internally: if more than EMBEDDING_BATCH_SIZE texts are
    passed to embed(), they are split into sub-batches and each sub-batch is
    sent in a separate HTTP request. This prevents timeouts on large files.
    """

    def __init__(self, config: EmbeddingConfig) -> None:
        self._url = config.url.rstrip("/")
        self._model = config.model
        # A single AsyncClient is reused across calls for connection pooling.
        self._http = httpx.AsyncClient(timeout=60.0)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* and return one vector per string.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            List of float vectors, one per input string, in the same order.

        Raises:
            EmbeddingUnavailableError: Ollama is not running or unreachable.
        """
        results: list[list[float]] = []

        for batch in _batched(texts, EMBEDDING_BATCH_SIZE):
            vectors = await self._embed_batch(batch)
            results.extend(vectors)

        return results

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Send a single batch request to Ollama and return the embeddings."""
        try:
            response = await self._http.post(
                f"{self._url}/api/embed",
                json={"model": self._model, "input": texts},
            )
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise EmbeddingUnavailableError(
                f"Cannot reach Ollama at {self._url}. "
                "Is Ollama running? Check your config.yaml embedding.url."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise EmbeddingUnavailableError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc

        data = response.json()

        if "embeddings" not in data:
            raise ValueError(
                f"Unexpected Ollama response shape — missing 'embeddings' key: {data}"
            )

        return data["embeddings"]

    async def aclose(self) -> None:
        """Release the underlying HTTP connection pool."""
        await self._http.aclose()


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _batched(items: list, size: int):
    """Yield successive chunks of *size* from *items*."""
    for i in range(0, len(items), size):
        yield items[i : i + size]
