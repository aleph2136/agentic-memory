"""
Application-level exceptions for codebase-memory.

Defining all custom exception types in one place makes it easy to:
  - Import them from tool handlers without creating circular dependencies.
  - Catch specific error categories in the server layer and convert them
    to appropriate MCP error responses.
  - Write targeted tests for each error path.

Hierarchy:
  CodebaseMemoryError          — base class for all app errors
    ├── ConfigError            — config.yaml is missing or malformed
    ├── EmbeddingUnavailableError — embedding provider is unreachable
    ├── SCMError               — base for source-control errors
    │   └── SCMAuthError       — clone failed due to bad credentials
    ├── ProjectError           — base for project-management errors
    │   ├── ProjectNotFoundError
    │   └── ProjectAlreadyExistsError
    └── ChunkNotFoundError     — get_chunk called with unknown ID
"""


class CodebaseMemoryError(Exception):
    """Base class for all codebase-memory application errors."""


# ---------------------------------------------------------------------------
# Configuration errors
# ---------------------------------------------------------------------------

class ConfigError(CodebaseMemoryError):
    """Raised when config.yaml is missing, unreadable, or contains invalid values."""


# ---------------------------------------------------------------------------
# Embedding errors
# ---------------------------------------------------------------------------

class EmbeddingUnavailableError(CodebaseMemoryError):
    """Raised when the configured embedding provider cannot be reached.

    The most common cause is Ollama not running locally, or an incorrect URL
    in config.yaml. The error message includes the URL that was attempted so
    the user knows exactly where the server tried to connect.
    """


# ---------------------------------------------------------------------------
# SCM errors
# ---------------------------------------------------------------------------

class SCMError(CodebaseMemoryError):
    """Base class for source-control errors."""


class SCMAuthError(SCMError):
    """Raised when a repository clone fails due to authentication problems.

    This typically means the token in config.yaml (or SCM_TOKEN env var) is
    missing, expired, or lacks the required scopes for the repository.
    """


# ---------------------------------------------------------------------------
# Project-management errors
# ---------------------------------------------------------------------------

class ProjectError(CodebaseMemoryError):
    """Base class for project-management errors."""


class ProjectNotFoundError(ProjectError):
    """Raised when an operation references a project_id that does not exist."""

    def __init__(self, project_id: str) -> None:
        super().__init__(f"No project found with id '{project_id}'")
        self.project_id = project_id


class ProjectAlreadyExistsError(ProjectError):
    """Raised when register_project is called with a name whose slug already exists.

    The caller should either use a different name or call reindex_project to
    refresh the existing project's index.
    """

    def __init__(self, project_id: str) -> None:
        super().__init__(
            f"A project with id '{project_id}' already exists. "
            "Use reindex_project to refresh it, or choose a different name."
        )
        self.project_id = project_id


# ---------------------------------------------------------------------------
# Retrieval errors
# ---------------------------------------------------------------------------

class ChunkNotFoundError(CodebaseMemoryError):
    """Raised when get_chunk is called with an ID that doesn't exist in either collection."""

    def __init__(self, chunk_id: str) -> None:
        super().__init__(f"No chunk found with id '{chunk_id}'")
        self.chunk_id = chunk_id
