"""
embedding package — pluggable embedding provider clients.

The application talks to exactly one provider at a time, chosen by the
`embedding.provider` key in config.yaml. All providers implement the same
EmbeddingClient protocol (client.py) so the rest of the code never needs
to know which concrete implementation is in use.

Providers:
  ollama  → OllamaEmbeddingClient  (ollama.py)
  openai  → OpenAIEmbeddingClient  (openai.py)
  custom  → OpenAICompatEmbeddingClient (compat.py)
              — any OpenAI-compatible endpoint: LM Studio, vLLM, etc.

All providers automatically batch large input lists to stay within
per-request limits. See config/defaults.py EMBEDDING_BATCH_SIZE.
"""
