# Evaluating Agentic RAG Systems

Evaluating an agentic RAG pipeline requires checking both retrieval quality and
generation faithfulness.

Retrieval metrics include Recall@k and Mean Reciprocal Rank (MRR).
Generation metrics include citation precision (do cited source IDs actually support
the claim?) and end-to-end task completion rate.

Deterministic fake LLMs enable fast offline regression tests in CI without API keys.
