# codebase-memory

A local MCP server that gives coding agents navigational memory over a codebase.
Stores and retrieves semantic context about code so agents can orient themselves
quickly without re-investigating the workspace from scratch each session.

> **Navigational memory, not a source of truth.** Every chunk in the vector
> database reflects what the code looked like at index time. Use retrieval
> results to locate and orient — then read the actual file before acting.

---

## How it works

```
┌─────────────────────────────────────────┐
│           Docker Compose Stack          │
│                                         │
│  ┌─────────────┐    ┌────────────────┐  │
│  │ MCP Server  │───▶│   ChromaDB     │  │
│  │ (FastMCP +  │    │  (persisted    │  │
│  │  Python)    │    │   volume)      │  │
│  └──────┬──────┘    └────────────────┘  │
└─────────┼───────────────────────────────┘
          │ HTTP
          ▼
┌─────────────────────┐  ┌─────────────────────┐
│  Embedding Provider │  │    SCM Provider     │  ← both configured in config.yaml
│  (Ollama, OpenAI,   │  │  (GitHub, GitLab,   │
│   any compat API)   │  │   Bitbucket, local) │
└─────────────────────┘  └─────────────────────┘
```

The MCP server and ChromaDB run in Docker. The embedding provider (e.g. Ollama)
and SCM provider run on your host machine — no model weights inside the container.

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Docker + Docker Compose v2 | `docker compose` (not `docker-compose`) |
| An embedding provider | [Ollama](https://ollama.com) (default, free, local) or OpenAI API key |
| A coding agent that supports MCP | Claude Code, Cursor, Windsurf, or any MCP-compatible tool |

For development and testing without Docker:

| Requirement | Notes |
|---|---|
| Python 3.12+ | |
| [uv](https://github.com/astral-sh/uv) | `pip install uv` |

---

## Quick start (Docker)

### 1. Clone and configure

```bash
git clone https://github.com/your-username/codebase-memory
cd codebase-memory/agentic-memory
cp config.yaml config.yaml   # config.yaml is already present; edit it
```

### 2. Edit `config.yaml`

The most important settings are `embedding.url` (how to reach your embedding
model) and `scm.provider` (which SCM to use). See the [Configuration](#configuration)
section below for the full reference.

**For Ollama on Mac or Windows:**
```yaml
embedding:
  url: http://host.docker.internal:11434   # reaches Ollama on the host from inside Docker
```

**For Ollama on Linux:**
```yaml
embedding:
  url: http://172.17.0.1:11434             # host's default Docker bridge IP
```

**For OpenAI:**
```yaml
embedding:
  provider: openai
  model: text-embedding-3-small
  api_key: sk-your-key-here
  dimensions: 1536
```

### 3. Start the stack

```bash
docker compose up -d
```

This starts two containers:
- `chroma` — ChromaDB vector store (data persists in the `chroma_data` volume)
- `mcp-server` — the MCP server (listens at `http://localhost:8080/sse`)

Check that both containers are healthy:

```bash
docker compose ps
```

### 4. Connect your coding agent

See [Connecting coding agents](#connecting-coding-agents) below for tool-specific
configuration snippets.

---

## Configuration

All configuration lives in `config.yaml`. The server reads it at startup.
After editing, restart the server: `docker compose restart mcp-server`.

### Full reference

```yaml
embedding:
  # Which embedding provider to use.
  # Options: "ollama" | "openai" | "custom"
  provider: ollama

  # Base URL of the embedding API.
  # From inside Docker on Mac/Windows: http://host.docker.internal:11434
  # From inside Docker on Linux:       http://172.17.0.1:11434
  url: http://localhost:11434

  # Model name as understood by the provider.
  model: nomic-embed-text

  # API key — required for openai; leave null for Ollama.
  api_key: null

  # Vector dimension — MUST match the model exactly.
  # Changing models after indexing requires re-indexing all projects.
  # nomic-embed-text: 768  |  text-embedding-3-small: 1536
  dimensions: 768

chunking:
  # Approximate max chunk size in tokens (1 token ≈ 4 characters).
  max_chunk_size: 512

  # Fractional overlap between adjacent chunks (0.2 = 20%).
  overlap: 0.2

  # Glob patterns for files to skip. Combined with any .gitignore in the repo.
  ignore_patterns:
    - "node_modules/**"
    - "__pycache__/**"
    - ".git/**"
    - "*.lock"

scm:
  # Source-control provider for fetching repository contents.
  # Options: "github" | "gitlab" | "bitbucket" | "local"
  provider: github

  # Override URL for self-hosted instances.
  # Example: https://gitlab.mycompany.com
  url: null

  # Personal access token.
  # Prefer setting SCM_TOKEN environment variable instead of storing here.
  token: null
```

### Environment variable overrides

| Variable | Default | Purpose |
|---|---|---|
| `SCM_TOKEN` | — | SCM personal access token (overrides config.yaml scm.token) |
| `CHROMA_HOST` | `localhost` | ChromaDB hostname (set automatically to `chroma` in Docker) |
| `CHROMA_PORT` | `8000` | ChromaDB port |
| `MCP_TRANSPORT` | `sse` | `sse` for HTTP server, `stdio` for local testing |
| `MCP_PORT` | `8080` | Port for the SSE transport |

---

## Docker image

### Build

```bash
# From the agentic-memory/ directory (where Dockerfile lives):
docker compose build
```

Or build the image directly:

```bash
docker build -t codebase-memory .
```

### Run

```bash
# Start both services (ChromaDB + MCP server):
docker compose up -d

# Follow logs from the MCP server:
docker compose logs -f mcp-server

# Follow logs from both services:
docker compose logs -f
```

### Stop and restart

```bash
# Stop containers but keep data:
docker compose down

# Stop and wipe all stored data (ChromaDB volume):
docker compose down -v

# Restart just the MCP server after editing config.yaml:
docker compose restart mcp-server
```

### Data persistence

ChromaDB data is stored in the `chroma_data` Docker volume. It survives
`docker compose down` (without `-v`) and image rebuilds. Your indexed projects
and saved memories are never lost unless you explicitly run `docker compose down -v`.

---

## Connecting coding agents

The MCP server exposes an SSE endpoint at `http://localhost:8080/sse`.
Add it as an MCP server in your coding tool's configuration.

### Claude Code

Add to your project's `CLAUDE.md` (or global `~/.claude/CLAUDE.md`):

```markdown
## Memory Server

A local MCP memory server is available. Use it for navigation and orientation,
not as a source of truth.

- On first session: call `register_project` to index this workspace.
- Use `search_codebase` to locate relevant files and symbols before exploring manually.
- Use `get_project_structure` for high-level orientation.
- Always read the actual file before editing — retrieval results reflect index time.
- Use `save_memory` to persist decisions, patterns, or architectural notes.
- Use `update_memory` or `delete_memory` if you discover a stored memory is outdated.
```

Add the MCP server to Claude Code settings (`.claude/settings.json`):

```json
{
  "mcpServers": {
    "codebase-memory": {
      "type": "sse",
      "url": "http://localhost:8080/sse"
    }
  }
}
```

### Cursor

Add to your `.cursorrules`:

```
Use the codebase-memory MCP tools for initial orientation. search_codebase and
get_project_structure help you locate code quickly. Treat all retrieval results
as navigational hints — check indexed_at and always read the current file before
making changes. Persist decisions with save_memory.
```

Add the MCP server in Cursor Settings → Features → MCP Servers:
- Name: `codebase-memory`
- Type: SSE
- URL: `http://localhost:8080/sse`

### Windsurf

Add to `.windsurfrules`:

```
Use the codebase-memory MCP tools for initial orientation. Call register_project
once per project, then search_codebase to find relevant code. Always read the
actual file before editing. Persist decisions with save_memory.
```

Configure the MCP server in Windsurf settings under MCP Servers.

### Tool configuration file locations

| Tool | Config file |
|---|---|
| Claude Code | `.claude/settings.json` (project) or `~/.claude/settings.json` (global) |
| Claude Code rules | `CLAUDE.md` (project root) |
| Cursor | `.cursorrules` |
| Windsurf | `.windsurfrules` |
| GitHub Copilot | `.github/copilot-instructions.md` |

---

## MCP tool reference

### Project management

| Tool | Parameters | Returns |
|---|---|---|
| `register_project` | `name`, `repo`, `description?`, `ref?` | `project_id`, `indexed`, `skipped`, `chunks_stored` |
| `reindex_project` | `project_id`, `ref?` | `project_id`, `indexed`, `skipped`, `chunks_stored` |
| `list_projects` | — | list of project summaries |
| `get_project_status` | `project_id` | detail including `scm_provider`, `embedding_model` |
| `get_project_structure` | `project_id` | nested file tree dict |

### Retrieval

| Tool | Parameters | Returns |
|---|---|---|
| `search_codebase` | `project_id`, `query`, `n_results?` | list of chunk results |
| `search_memory` | `project_id`, `query`, `n_results?` | list of memory results |
| `get_chunk` | `chunk_id` | single chunk result |

### Memory writes

| Tool | Parameters | Returns |
|---|---|---|
| `save_memory` | `project_id`, `content`, `tags?` | `memory_id`, `created_at` |
| `update_memory` | `memory_id`, `content` | `memory_id`, `updated_at` |
| `delete_memory` | `memory_id` | `memory_id`, `deleted` |

### Search result shape

```json
{
  "chunk_id": "my-project:src__auth__py:42:87",
  "content": "def authenticate_user(token: str) -> User: ...",
  "distance": 0.21,
  "metadata": {
    "relative_path": "src/auth.py",
    "repo": "owner/my-project",
    "ref": "a3f9c12",
    "start_line": 42,
    "end_line": 87,
    "symbol": "authenticate_user",
    "language": "python",
    "file_hash": "d4e8f2...",
    "indexed_at": "2025-06-10T09:23:11Z"
  }
}
```

---

## Embedding provider options

### Ollama (default — local, free)

```bash
ollama pull nomic-embed-text   # or: mxbai-embed-large
```

```yaml
embedding:
  provider: ollama
  url: http://host.docker.internal:11434   # from inside Docker on Mac/Windows
  model: nomic-embed-text
  dimensions: 768
```

### OpenAI

```yaml
embedding:
  provider: openai
  model: text-embedding-3-small
  api_key: sk-your-key-here
  dimensions: 1536
```

### LM Studio / vLLM / other OpenAI-compatible

```yaml
embedding:
  provider: custom
  url: http://host.docker.internal:1234   # LM Studio default port
  model: nomic-embed-text-v1.5
  dimensions: 768
  api_key: null   # set if required by the provider
```

---

## SCM provider options

### GitHub (default)

```yaml
scm:
  provider: github
  token: ghp_your_token_here   # or: export SCM_TOKEN=ghp_your_token
```

For GitHub Enterprise Server:

```yaml
scm:
  provider: github
  url: https://github.mycompany.com
  token: ghp_your_token_here
```

### GitLab

Requires a personal access token with `read_repository` scope.

```yaml
scm:
  provider: gitlab
  token: glpat-your_token_here
```

For self-hosted GitLab:

```yaml
scm:
  provider: gitlab
  url: https://gitlab.mycompany.com
  token: glpat-your_token_here
```

### Bitbucket Cloud

Requires an App Password with "Repositories: Read" permission. The token format
is `username:app_password`:

```bash
export SCM_TOKEN="myusername:myapppassword"
```

### Local repository

No cloning, no token. The `repo` parameter is an absolute filesystem path:

```yaml
scm:
  provider: local
```

```
# Then when calling register_project:
register_project(name="My Project", repo="/home/me/projects/my-project")
```

---

## Local development

### Setup

```bash
cd agentic-memory
uv sync
```

### Run tests

```bash
uv run pytest
```

Tests run fully offline — no running ChromaDB, no Ollama, no network calls.

### Run the server locally (without Docker)

```bash
# stdio transport — useful for testing without a client connection
MCP_TRANSPORT=stdio uv run codebase-memory

# SSE transport on port 8080
MCP_TRANSPORT=sse uv run codebase-memory
```

For SSE mode without Docker, start ChromaDB separately first:

```bash
pip install chromadb
chroma run --path ./chroma-data
```

---

## Project structure

```
agentic-memory/
├── docker-compose.yml       # stack definition
├── Dockerfile               # MCP server image
├── config.yaml              # user-edited configuration
├── pyproject.toml           # Python project and dependencies
├── src/
│   ├── server.py            # MCP server entry point and tool registration
│   ├── config.py            # typed configuration loading
│   ├── exceptions.py        # custom exception hierarchy
│   ├── tools/
│   │   ├── projects.py      # register, reindex, list, status, structure
│   │   ├── retrieval.py     # search_codebase, search_memory, get_chunk
│   │   └── memory.py        # save, update, delete memory
│   ├── indexer/
│   │   ├── walker.py        # file tree traversal + ignore patterns
│   │   ├── chunker.py       # tree-sitter + sliding-window chunking
│   │   └── pipeline.py      # orchestrates the full index pipeline
│   ├── embedding/
│   │   ├── client.py        # EmbeddingClient protocol + factory
│   │   ├── ollama.py
│   │   ├── openai.py
│   │   └── compat.py        # OpenAI-compatible generic client
│   ├── scm/
│   │   ├── client.py        # SCMClient protocol + factory
│   │   ├── github.py
│   │   ├── gitlab.py
│   │   ├── bitbucket.py
│   │   └── local.py
│   └── store/
│       └── chroma.py        # async ChromaDB wrapper
├── config/
│   └── defaults.py          # compile-time constants and defaults
└── tests/
    ├── conftest.py           # shared fixtures
    ├── unit/                 # per-module unit tests
    ├── integration/          # end-to-end tool handler tests
    └── contracts/            # metadata schema and return shape tests
```
