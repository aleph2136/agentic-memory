# =============================================================================
# codebase-memory — Dockerfile
# =============================================================================
# Multi-stage build to keep the final image lean.
#
# Stage 1 (builder): installs Python dependencies using uv so that we get a
#   complete, reproducible set of wheels before copying anything into Stage 2.
#
# Stage 2 (runtime): copies the installed packages and application source into
#   a clean slim image. No build tools are included in the final layer.
#
# The embedding provider and SCM provider both run OUTSIDE this container.
# Reach them from inside the container via:
#   Mac / Windows  — http://host.docker.internal:<port>
#   Linux          — http://172.17.0.1:<port>  (or use --add-host in compose)
# =============================================================================

# ---- Stage 1: dependency installation ----------------------------------------
FROM python:3.12-slim AS builder

# uv is Astral's fast Python package manager; we use it to install deps.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /build

# Copy only the files needed to resolve and install dependencies.
# Doing this before copying source code means Docker's layer cache is reused
# whenever only the source changes (not the dependency list).
COPY pyproject.toml ./

# Install all runtime dependencies into an isolated virtual environment.
# --no-dev skips test/dev dependencies — they are not needed in production.
RUN uv venv /opt/venv && \
    uv pip install --python /opt/venv/bin/python \
    mcp[cli] uvicorn[standard] chromadb httpx \
    "tree-sitter>=0.22" tree-sitter-python tree-sitter-javascript \
    tree-sitter-typescript tree-sitter-java \
    gitpython pyyaml python-slugify anyio

# ---- Stage 2: runtime image --------------------------------------------------
FROM python:3.12-slim AS runtime

# Copy the pre-built virtual environment from the builder stage.
COPY --from=builder /opt/venv /opt/venv

# Make the venv's Python and scripts the default for this container.
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Copy application source. Each COPY is a separate layer so that changing
# config/ doesn't bust the cache for src/ and vice versa.
COPY src/ ./src/
COPY config/ ./config/

# The MCP server listens on this port when MCP_TRANSPORT=sse (the default).
EXPOSE 8080

# Start the MCP server in SSE (HTTP) transport mode so coding agents can
# connect to it over the network at http://<host>:8080/sse.
CMD ["python", "-m", "src.server"]
