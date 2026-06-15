"""
store package — ChromaDB access layer.

All reads and writes to the vector database go through ChromaStore (chroma.py).
The rest of the application never imports chromadb directly; it always goes
through this package so that the Chroma client can be swapped or mocked in tests
by replacing the singleton in chroma.py.
"""
