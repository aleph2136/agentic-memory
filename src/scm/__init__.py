"""
scm package — pluggable source-control provider clients.

The indexer never reads files from the local filesystem directly. Instead it
asks the SCM client to clone the repository into a temporary directory, walks
the local copy, and then asks the client to clean up. This design means:

  - The server does not need the repository mounted as a volume.
  - Indexing always reflects the exact state at a specific git ref.
  - Switching from GitHub to GitLab (or to a local repo) only requires a
    config.yaml change, not a code change.

Providers:
  github    → GitHubSCMClient    (github.py)
  gitlab    → GitLabSCMClient    (gitlab.py)
  bitbucket → BitbucketSCMClient (bitbucket.py)
  local     → LocalSCMClient     (local.py)  — no cloning; walks path directly
"""
