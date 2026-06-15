"""
Local SCM client — walks a local repository directory directly.

Use this provider when the repository is already on the machine running the
server and you don't need to clone it from a remote host. This is the fastest
option and requires no authentication tokens.

Configure in config.yaml:
  scm:
    provider: local

Then pass the absolute path to the repository as the `repo` parameter when
calling register_project:
  register_project(name="my-project", repo="/home/me/projects/my-project")

The `ref` parameter is accepted but ignored — the local filesystem state is
used as-is, not a specific git ref. If you need ref-specific indexing, use
one of the remote providers (github, gitlab, bitbucket).
"""

from __future__ import annotations

from pathlib import Path

from src.exceptions import SCMError


class LocalSCMClient:
    """SCM client that treats a local directory as the repository source.

    clone_to_temp() returns the directory as-is (no cloning happens).
    cleanup() is a no-op (the original directory must not be deleted).
    """

    async def clone_to_temp(self, repo: str, ref: str) -> Path:
        """Validate *repo* as a local path and return it directly.

        Args:
            repo: Absolute path to the local repository directory.
            ref:  Ignored — the current filesystem state is used.

        Returns:
            Path object pointing to the repository directory.

        Raises:
            SCMError: If *repo* does not exist or is not a directory.
        """
        path = Path(repo)

        if not path.exists():
            raise SCMError(
                f"Local repository path does not exist: {repo}. "
                "Provide an absolute path to an existing directory."
            )

        if not path.is_dir():
            raise SCMError(
                f"Local repository path is not a directory: {repo}."
            )

        return path

    async def cleanup(self, path: Path) -> None:
        """No-op for local paths — the original directory must not be deleted."""
        # Intentionally empty. The local provider never creates a temp directory,
        # so there is nothing to clean up.
        pass
