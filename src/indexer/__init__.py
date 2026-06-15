"""
indexer package — file walking, code chunking, and the full index pipeline.

Modules:
  walker.py   — traverse a cloned repo, apply ignore patterns, detect binary files
  chunker.py  — split source files into chunks at function/class boundaries (tree-sitter)
                or by sliding window (fallback for markdown, config, unknown types)
  pipeline.py — orchestrate walk → hash-check → chunk → embed → upsert → cleanup

The pipeline is the only entry point the tool handlers call directly. Walker
and chunker are internal to the pipeline but are also tested independently.
"""
