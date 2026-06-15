"""
tools package — MCP tool handler implementations.

Each module in this package implements a group of related MCP tools as plain
async functions. The server (src/server.py) registers them using the
@mcp.tool() decorator. Keeping the implementations here and the registrations
in server.py means:

  - Tool logic can be tested directly by calling the functions (no MCP layer needed).
  - server.py stays thin — it only contains registration and startup code.
  - Adding a new tool is a two-step change: implement it here, register it there.

Modules:
  projects.py  — register_project, reindex_project, list_projects,
                 get_project_status, get_project_structure
  retrieval.py — search_codebase, search_memory, get_chunk
  memory.py    — save_memory, update_memory, delete_memory
"""
