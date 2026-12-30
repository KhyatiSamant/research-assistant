# Hybrid Search in RAG

Dense vector embeddings capture semantic similarity (paraphrases and synonyms),
while sparse lexical search such as BM25 excels at exact identifiers, error codes,
and rare proper nouns.

Hybrid search combines dense and sparse scores—often using Reciprocal Rank Fusion
(RRF)—to achieve higher recall than either method alone.
