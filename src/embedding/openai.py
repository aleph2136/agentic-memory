"""
OpenAI embedding provider client.

Uses OpenAI's /v1/embeddings endpoint. Requires an API key in config.yaml
(embedding.api_key) or the OPENAI_API_KEY environment variable is NOT checked
here — we rely on the config system exclusively to keep auth handling consistent.

API reference: https://platform.openai.com/docs/api-reference/embeddings

Endpoint used: POST https://api.openai.com/v1/embeddings
  Request:  { "model": "<name>", "input": ["text1", "text2", ...] }
  Response: { "data": [{ "index": 0, "embedding": [...] }, ...] }

Note the response shape: vectors come back as a list of objects (not a plain
list of vectors), and they may not be in the same order as the input. We sort
by the `index` field to guarantee output order matches input order.
"""

from __future__ import annotations

import httpx

from config.defaults import EMBEDDING_BATCH_SIZE
from src.config import EmbeddingConfig
from src.exceptions import EmbeddingUnavailableError

OPENAI_EMBED_URL = "https://api.openai.com/v1/embeddings"


class OpenAIEmbeddingClient:
    """Embeds text using the OpenAI embeddings API.

    Handles batching internally: OpenAI accepts up to 2048 inputs per request,
    but we use EMBEDDING_BATCH_SIZE (256) to stay comfortably within limits and
    keep individual requests from becoming slow on large batches.
    """

    def __init__(self, config: EmbeddingConfig) -> None:
        self._model = config.model
        self._base_url = OPENAI_EMBED_URL  # subclass or compat client may override

        if not config.api_key:
            raise ValueError(
                "embedding.api_key is required for the openai provider. "
                "Set it in config.yaml or use provider: ollama for local embeddings."
            )

        self._headers = {
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        }
        self._http = httpx.AsyncClient(timeout=60.0)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* and return one vector per string.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            List of float vectors in the same order as *texts*.

        Raises:
            EmbeddingUnavailableError: OpenAI API is unreachable or returns an error.
        """
        results: list[list[float]] = []

        for batch in _batched(texts, EMBEDDING_BATCH_SIZE):
            vectors = await self._embed_batch(batch)
            results.extend(vectors)

        return results

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Send one batch to the OpenAI endpoint and return vectors in input order."""
        try:
            response = await self._http.post(
                self._base_url,
                headers=self._headers,
                json={"model": self._model, "input": texts},
            )
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise EmbeddingUnavailableError(
                f"Cannot reach OpenAI at {self._base_url}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise EmbeddingUnavailableError(
                f"OpenAI returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc

        data = response.json()

        if "data" not in data:
            raise ValueError(
                f"Unexpected OpenAI response shape — missing 'data' key: {data}"
            )

        # Sort by index to guarantee output order matches input order.
        # The API spec says order is not guaranteed.
        items = sorted(data["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in items]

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
