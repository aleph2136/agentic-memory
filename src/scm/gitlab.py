"""
GitLab SCM client — shallow-clones repositories from GitLab.

Supports both gitlab.com and self-hosted GitLab instances. For self-hosted
instances, set `scm.url` in config.yaml to your GitLab base URL
(e.g. https://gitlab.mycompany.com).

Authentication
--------------
Set `scm.token` in config.yaml or export SCM_TOKEN as an environment variable.
GitLab personal access tokens need the `read_repository` scope.
Project access tokens with `read_repository` also work.

This client is structurally identical to the GitHub client; the only difference
is the clone URL format and the default base host.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import anyio
import git
import git.exc

from src.config import SCMConfig
from src.exceptions import SCMAuthError, SCMError

_AUTH_ERROR_MARKERS = (
    "Authentication failed",
    "could not read Username",
    "Repository not found",
    "access denied",
    "HTTP Basic: Access denied",
)


class GitLabSCMClient:
    """Clones GitLab repositories via HTTPS using a personal access token.

    Args:
        config: The SCM section of AppConfig.
    """

    def __init__(self, config: SCMConfig) -> None:
        base_host = (config.url or "https://gitlab.com").rstrip("/")
        self._base_host = base_host
        self._token = config.token

    def _clone_url(self, repo: str) -> str:
        """Build an authenticated HTTPS clone URL for *repo*.

        GitLab accepts `oauth2` as the username for personal access tokens,
        which is the same format as GitHub.
        """
        host = self._base_host.replace("https://", "").replace("http://", "")
        scheme = "https" if "https" in self._base_host else "http"

        if self._token:
            return f"{scheme}://oauth2:{self._token}@{host}/{repo}.git"
        return f"{scheme}://{host}/{repo}.git"

    async def clone_to_temp(self, repo: str, ref: str) -> Path:
        """Shallow-clone *repo* at *ref* into a new temp directory.

        Args:
            repo: Repository identifier in "namespace/name" or "group/subgroup/name" format.
            ref:  Branch name, tag, or commit SHA to index.

        Returns:
            Path to the temporary directory containing the repo tree.

        Raises:
            SCMAuthError: Token is missing, expired, or lacks required permissions.
            SCMError:     Any other clone failure.
        """
        temp_dir = Path(tempfile.mkdtemp(prefix="codebase-memory-"))
        clone_url = self._clone_url(repo)

        try:
            await anyio.to_thread.run_sync(
                lambda: git.Repo.clone_from(
                    clone_url,
                    str(temp_dir),
                    depth=1,
                    branch=ref,
                )
            )
        except git.exc.GitCommandError as exc:
            err = str(exc)

            if any(marker in err for marker in _AUTH_ERROR_MARKERS):
                raise SCMAuthError(
                    f"GitLab clone failed for '{repo}': authentication error. "
                    "Check your SCM_TOKEN or config.yaml scm.token."
                ) from exc

            # Retry for commit SHA refs.
            try:
                await self._clone_sha(clone_url, ref, temp_dir)
            except git.exc.GitCommandError as sha_exc:
                raise SCMError(
                    f"GitLab clone failed for '{repo}' at ref '{ref}': {sha_exc}"
                ) from sha_exc

        return temp_dir

    async def _clone_sha(self, clone_url: str, sha: str, target: Path) -> None:
        """Two-step fetch for a commit SHA that can't be cloned with --branch."""
        repo = await anyio.to_thread.run_sync(
            lambda: git.Repo.clone_from(clone_url, str(target), depth=1)
        )
        await anyio.to_thread.run_sync(
            lambda: repo.remotes.origin.fetch(sha, depth=1)
        )
        await anyio.to_thread.run_sync(lambda: repo.git.checkout(sha))

    async def cleanup(self, path: Path) -> None:
        """Delete the temporary directory created by clone_to_temp."""
        await anyio.to_thread.run_sync(lambda: shutil.rmtree(path, ignore_errors=True))
