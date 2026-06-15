"""
Default values for all configuration fields.

These constants serve two purposes:
  1. They document what the valid/expected values look like.
  2. They fill in any key that is missing from the user's config.yaml,
     so the server starts with reasonable behavior even with a minimal config.

Nothing in this file has side effects — it is safe to import anywhere.
"""

# ---------------------------------------------------------------------------
# Embedding defaults
# ---------------------------------------------------------------------------

DEFAULT_EMBEDDING_PROVIDER = "ollama"
DEFAULT_EMBEDDING_URL = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "mxbai-embed-large"
DEFAULT_EMBEDDING_DIMENSIONS = 1024

# ---------------------------------------------------------------------------
# Chunking defaults
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_SIZE = 512   # approximate token limit per chunk (1 token ≈ 4 chars)
DEFAULT_OVERLAP = 0.2      # 20% overlap between adjacent chunks

# Files and directories to skip during the walk phase of indexing.
# These patterns use fnmatch glob syntax and are applied relative to the
# repository root. Users can extend this list via config.yaml.
DEFAULT_IGNORE_PATTERNS: list[str] = [
    "node_modules/**",
    "__pycache__/**",
    ".git/**",
    "dist/**",
    "build/**",
    ".venv/**",
    "venv/**",
    "*.lock",
    "*.min.js",
    "*.min.css",
    "*.map",
]

# ---------------------------------------------------------------------------
# SCM defaults
# ---------------------------------------------------------------------------

DEFAULT_SCM_PROVIDER = "github"

# ---------------------------------------------------------------------------
# Retrieval defaults
# ---------------------------------------------------------------------------

DEFAULT_N_RESULTS = 10   # number of results returned by search_* tools

# ---------------------------------------------------------------------------
# Server defaults
# ---------------------------------------------------------------------------

DEFAULT_CHROMA_HOST = "localhost"
DEFAULT_CHROMA_PORT = 8000
DEFAULT_MCP_TRANSPORT = "sse"
MCP_SERVER_PORT = 8080

# ---------------------------------------------------------------------------
# File-tree entry-point heuristics
# ---------------------------------------------------------------------------

# Files and directory names that are flagged as likely entry points when
# building a project structure tree (get_project_structure tool).
# Agents use this to orient quickly on cold start.
ENTRY_POINT_NAMES: frozenset[str] = frozenset({
    "main.py",
    "app.py",
    "server.py",
    "index.ts",
    "index.js",
    "index.tsx",
    "main.ts",
    "main.go",
    "main.java",
    "Program.cs",
    "src",
    "lib",
    "app",
})

# ---------------------------------------------------------------------------
# Indexer batch sizes
# ---------------------------------------------------------------------------

# Maximum number of text chunks sent to the embedding provider in one request.
# Keeps individual requests from timing out on large files.
EMBEDDING_BATCH_SIZE = 256
