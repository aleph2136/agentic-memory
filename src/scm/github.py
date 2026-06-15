"""
GitHub SCM client — shallow-clones repositories from GitHub.

Supports both github.com and GitHub Enterprise Server. For self-hosted
instances, set `scm.url` in config.yaml to the base URL of your instance
(e.g. https://github.mycompany.com).

Authentication
--------------
Set `scm.token` in config.yaml or export SCM_TOKEN as an environment variable.
For public repositories, a token is optional (but rate limits apply without one).
For private repositories, the token needs at least the `repo` scope.

Clone strategy
--------------
We perform a --depth 1 clone, which fetches only the file tree at the target
ref — not the full git history. This is much faster than a full clone on large
repositories and is all we need for indexing purposes.

Ref handling quirk
------------------
`git clone --branch <ref>` works for branch names and tags, but NOT for
arbitrary commit SHAs. For SHA refs we fall back to a two-step process:
  1. Clone the default branch (still --depth 1 for speed)
  2. git fetch --depth 1 origin <sha>  → fetches just that commit's tree
  3. git checkout <sha>
This fallback is triggered automatically when the initial clone fails.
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

# Error substrings that indicate an auth failure vs. other git errors.
_AUTH_ERROR_MARKERS = (
    "Authentication failed",
    "could not read Username",
    "Repository not found",
    "access denied",
)


class GitHubSCMClient:
    """Clones GitHub repositories via HTTPS using a personal access token.

    Args:
        config: The SCM section of AppConfig.
    """

    def __init__(self, config: SCMConfig) -> None:
        base_host = (config.url or "https://github.com").rstrip("/")
        self._base_host = base_host
        self._token = config.token  # may be None for public repos

    def _clone_url(self, repo: str) -> str:
        """Build an authenticated HTTPS clone URL for *repo*.

        The token is embedded in the URL so git doesn't prompt for credentials.
        For unauthenticated access (no token), the URL has no credentials.
        """
        host = self._base_host.replace("https://", "").replace("http://", "")
        scheme = "https" if "https" in self._base_host else "http"

        if self._token:
            return f"{scheme}://oauth2:{self._token}@{host}/{repo}.git"
        return f"{scheme}://{host}/{repo}.git"

    async def clone_to_temp(self, repo: str, ref: str) -> Path:
        """Shallow-clone *repo* at *ref* into a new temp directory.

        Args:
            repo: Repository identifier in "owner/name" format.
            ref:  Branch name, tag, or commit SHA to index.

        Returns:
            Path to the temporary directory containing the repo tree.

        Raises:
            SCMAuthError: Token is missing or lacks required permissions.
            SCMError:     Any other clone failure.
        """
        temp_dir = Path(tempfile.mkdtemp(prefix="codebase-memory-"))
        clone_url = self._clone_url(repo)

        try:
            # Try the fast path first: --branch works for branches and tags.
            await anyio.to_thread.run_sync(
                lambda: git.Repo.clone_from(
                    clone_url,
                    str(temp_dir),
                    depth=1,
                    branch=ref,
                    no_single_branch=True,
                )
            )
        except git.exc.GitCommandError as exc:
            err = str(exc)

            # If this looks like an auth error, surface it clearly.
            if any(marker in err for marker in _AUTH_ERROR_MARKERS):
                raise SCMAuthError(
                    f"GitHub clone failed for '{repo}': authentication error. "
                    "Check your SCM_TOKEN or config.yaml scm.token."
                ) from exc

            # The ref might be a commit SHA — try the two-step fallback.
            try:
                await self._clone_sha(clone_url, ref, temp_dir)
            except git.exc.GitCommandError as sha_exc:
                raise SCMError(
                    f"GitHub clone failed for '{repo}' at ref '{ref}': {sha_exc}"
                ) from sha_exc

        return temp_dir

    async def _clone_sha(self, clone_url: str, sha: str, target: Path) -> None:
        """Fetch a specific commit SHA that can't be cloned with --branch.

        This is slower than the branch clone because it needs two round trips,
        but it's the only way to get an exact commit without fetching all history.
        """
        # First, clone just enough to initialise a local repo object.
        repo = await anyio.to_thread.run_sync(
            lambda: git.Repo.clone_from(clone_url, str(target), depth=1)
        )
        # Then fetch the specific commit and check it out.
        await anyio.to_thread.run_sync(
            lambda: repo.remotes.origin.fetch(sha, depth=1)
        )
        await anyio.to_thread.run_sync(
            lambda: repo.git.checkout(sha)
        )

    async def cleanup(self, path: Path) -> None:
        """Delete the temporary directory created by clone_to_temp."""
        await anyio.to_thread.run_sync(lambda: shutil.rmtree(path, ignore_errors=True))
