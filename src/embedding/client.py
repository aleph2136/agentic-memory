"""
EmbeddingClient protocol and provider factory.

Why a Protocol instead of an ABC?
----------------------------------
Python's typing.Protocol lets us write duck-typed code: any object with an
`embed()` method of the right signature satisfies the protocol, whether or
not it explicitly inherits from EmbeddingClient. This makes test mocks
trivial to write — a simple class with an `embed()` method works without
inheriting from anything or calling super().

Factory pattern
---------------
get_embedding_client() reads the provider name from config and returns the
appropriate concrete implementation. Centralising this lookup here means
changing the provider only requires editing config.yaml — no code change needed.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.config import EmbeddingConfig
from src.exceptions import ConfigError

# Module-level singleton. Initialised by init_embedding_client() at server startup.
_client: "EmbeddingClient | None" = None


@runtime_checkable
class EmbeddingClient(Protocol):
    """Interface that all embedding provider implementations must satisfy.

    The single method `embed` accepts a batch of text strings and returns
    a list of floating-point vectors — one vector per input string.

    Implementations are responsible for:
      - Internal batching (splitting large input lists to respect API limits)
      - Raising EmbeddingUnavailableError on connection failures
      - Raising ValueError on unexpected API response shapes
    """

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* and return one vector per input string.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            List of float vectors in the same order as *texts*.
            Each vector has length equal to the configured dimensions.

        Raises:
            EmbeddingUnavailableError: Provider is unreachable.
        """
        ...


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_embedding_client(config: EmbeddingConfig) -> EmbeddingClient:
    """Construct and return the appropriate EmbeddingClient for *config*.

    Args:
        config: The embedding section of AppConfig.

    Returns:
        A concrete EmbeddingClient ready to use.

    Raises:
        ConfigError: If config.provider is not a recognised value.
    """
    # Imports are local to defer loading httpx and provider-specific code
    # until a client is actually requested. This keeps import time fast.
    match config.provider:
        case "ollama":
            from src.embedding.ollama import OllamaEmbeddingClient
            return OllamaEmbeddingClient(config)

        case "openai":
            from src.embedding.openai import OpenAIEmbeddingClient
            return OpenAIEmbeddingClient(config)

        case "custom":
            from src.embedding.compat import OpenAICompatEmbeddingClient
            return OpenAICompatEmbeddingClient(config)

        case _:
            raise ConfigError(
                f"Unknown embedding provider '{config.provider}'. "
                "Valid options: ollama, openai, custom."
            )


# ---------------------------------------------------------------------------
# Module-level singleton management
# ---------------------------------------------------------------------------


def init_embedding_client(config: EmbeddingConfig) -> EmbeddingClient:
    """Create the shared EmbeddingClient singleton and return it.

    Call this once at server startup. All subsequent calls to
    get_client() return the same instance.
    """
    global _client
    _client = get_embedding_client(config)
    return _client


def get_client() -> EmbeddingClient:
    """Return the shared EmbeddingClient, raising if init was never called."""
    if _client is None:
        raise RuntimeError(
            "EmbeddingClient is not initialised. "
            "Call init_embedding_client() during server startup."
        )
    return _client
