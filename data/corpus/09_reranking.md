# Reranking Retrieved Passages

Initial bi-encoder vector retrieval is fast because document embeddings are
precomputed, but it scores query and passage independently.

A cross-encoder reranker scores each (query, passage) pair jointly, improving
precision in the top-k results passed to the writer LLM at the cost of extra latency.
