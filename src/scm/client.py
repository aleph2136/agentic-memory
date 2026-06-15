"""
SCMClient protocol and provider factory.

The SCMClient interface has exactly two methods:

  clone_to_temp(repo, ref) → Path
    Fetch the repository contents at *ref* into a temporary local directory
    and return its path. For remote providers this is a --depth 1 git clone.
    For the local provider it just returns the repo path as-is.

  cleanup(path)
    Remove the temporary directory created by clone_to_temp. For the local
    provider this is a no-op. Always called in a finally block by the pipeline
    to ensure temp directories are cleaned up even on error.

The `repo` parameter format depends on the provider:
  github / gitlab / bitbucket  — "owner/repo-name"  (e.g. "acme/backend")
  local                        — absolute filesystem path  (e.g. "/home/me/myproject")
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from src.config import SCMConfig
from src.exceptions import ConfigError

# Module-level singleton. Initialised by init_scm_client() at server startup.
_client: "SCMClient | None" = None


@runtime_checkable
class SCMClient(Protocol):
    """Interface that all SCM provider implementations must satisfy."""

    async def clone_to_temp(self, repo: str, ref: str) -> Path:
        """Fetch the repository at *ref* and return the path to a local copy.

        Args:
            repo: Repository identifier appropriate for the provider.
            ref:  Branch name, tag, or commit SHA to check out.

        Returns:
            Path to a local directory containing the repository tree at *ref*.

        Raises:
            SCMAuthError: Clone failed due to authentication problems.
            SCMError:     Any other SCM-related failure.
        """
        ...

    async def cleanup(self, path: Path) -> None:
        """Remove the directory returned by a previous clone_to_temp call.

        Args:
            path: The directory to remove. Safe to call with the original repo
                  path when using the local provider (it will be a no-op).
        """
        ...


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_scm_client(config: SCMConfig) -> SCMClient:
    """Construct and return the appropriate SCMClient for *config*.

    Args:
        config: The scm section of AppConfig.

    Returns:
        A concrete SCMClient ready to clone repositories.

    Raises:
        ConfigError: If config.provider is not a recognised value.
    """
    match config.provider:
        case "github":
            from src.scm.github import GitHubSCMClient
            return GitHubSCMClient(config)

        case "gitlab":
            from src.scm.gitlab import GitLabSCMClient
            return GitLabSCMClient(config)

        case "bitbucket":
            from src.scm.bitbucket import BitbucketSCMClient
            return BitbucketSCMClient(config)

        case "local":
            from src.scm.local import LocalSCMClient
            return LocalSCMClient()

        case _:
            raise ConfigError(
                f"Unknown SCM provider '{config.provider}'. "
                "Valid options: github, gitlab, bitbucket, local."
            )


# ---------------------------------------------------------------------------
# Module-level singleton management
# ---------------------------------------------------------------------------


def init_scm_client(config: SCMConfig) -> SCMClient:
    """Create the shared SCMClient singleton and return it."""
    global _client
    _client = get_scm_client(config)
    return _client


def get_client() -> SCMClient:
    """Return the shared SCMClient, raising if init was never called."""
    if _client is None:
        raise RuntimeError(
            "SCMClient is not initialised. "
            "Call init_scm_client() during server startup."
        )
    return _client
