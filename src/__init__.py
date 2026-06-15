"""
src package — the codebase-memory MCP server application.

Sub-packages:
  config    — runtime configuration loading and typed dataclasses
  embedding — pluggable embedding provider clients (Ollama, OpenAI, custom)
  scm       — pluggable SCM provider clients (GitHub, GitLab, Bitbucket, local)
  store     — ChromaDB wrapper for vector storage and retrieval
  indexer   — file walking, code chunking, and the full index pipeline
  tools     — MCP tool handler implementations (registered in server.py)

Entry point: server.py
"""
