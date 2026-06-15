"""
Bitbucket SCM client — shallow-clones repositories from Bitbucket Cloud.

Authentication
--------------
Bitbucket Cloud uses app passwords (not personal access tokens) for HTTPS
cloning. Create one at https://bitbucket.org/account/settings/app-passwords/
with the "Repositories: Read" permission.

Set `scm.token` to your app password in config.yaml or via SCM_TOKEN.
You also need to set your Bitbucket username in the clone URL — unlike GitHub
and GitLab, Bitbucket does not accept `oauth2` as the username.

Because Bitbucket requires a username, the token format is slightly different:
  username:app_password
Separate the two with a colon in SCM_TOKEN or config.yaml:
  SCM_TOKEN=myusername:myapppassword

If no colon is found in the token, the whole string is treated as an app
password and "x-token-auth" is used as the username (Bitbucket's legacy format).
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
)


class BitbucketSCMClient:
    """Clones Bitbucket Cloud repositories via HTTPS using an app password.

    Args:
        config: The SCM section of AppConfig.
    """

    def __init__(self, config: SCMConfig) -> None:
        self._token = config.token

    def _clone_url(self, repo: str) -> str:
        """Build an authenticated HTTPS clone URL for *repo*.

        Bitbucket's HTTPS clone format:
          https://<username>:<app-password>@bitbucket.org/<workspace>/<repo>.git

        If the token is in "username:password" format, split it; otherwise
        use Bitbucket's legacy x-token-auth placeholder as the username.
        """
        if self._token and ":" in self._token:
            username, password = self._token.split(":", 1)
            return f"https://{username}:{password}@bitbucket.org/{repo}.git"
        elif self._token:
            return f"https://x-token-auth:{self._token}@bitbucket.org/{repo}.git"
        return f"https://bitbucket.org/{repo}.git"

    async def clone_to_temp(self, repo: str, ref: str) -> Path:
        """Shallow-clone *repo* at *ref* into a new temp directory.

        Args:
            repo: Repository identifier in "workspace/repo-slug" format.
            ref:  Branch name, tag, or commit SHA to index.

        Returns:
            Path to the temporary directory containing the repo tree.

        Raises:
            SCMAuthError: App password is missing, expired, or has insufficient scope.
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
                    f"Bitbucket clone failed for '{repo}': authentication error. "
                    "Check your SCM_TOKEN. For Bitbucket, use an App Password "
                    "in the format 'username:apppassword'."
                ) from exc

            # Retry for commit SHA refs.
            try:
                await self._clone_sha(clone_url, ref, temp_dir)
            except git.exc.GitCommandError as sha_exc:
                raise SCMError(
                    f"Bitbucket clone failed for '{repo}' at ref '{ref}': {sha_exc}"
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
