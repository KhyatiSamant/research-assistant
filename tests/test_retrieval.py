"""Tests for Stage 2: chunking, ingestion, and Chroma retrieval on a fixture corpus."""

from __future__ import annotations

from pathlib import Path

import pytest

from research_assistant.ingest import chunk_text, ingest_corpus, load_documents
from research_assistant.retrieval import ChromaRetriever


def _write_fixture_corpus(root: Path) -> Path:
    corpus = root / "corpus"
    corpus.mkdir()
    (corpus / "01_sqlite.md").write_text(
        "# SQLite Checkpointing\n\n"
        "LangGraph uses a SQLite checkpointer keyed by thread_id to persist graph state.\n"
        "This enables crash recovery and deterministic resume across runs.\n",
        encoding="utf-8",
    )
    (corpus / "02_bm25.txt").write_text(
        "BM25 sparse lexical search excels at exact identifiers and error codes.\n"
        "Hybrid search combines BM25 with dense vector embeddings using RRF.\n",
        encoding="utf-8",
    )
    (corpus / "03_critic.md").write_text(
        "# Critic Loop\n\n"
        "A critic node verifies that every claim is grounded in retrieved passages.\n"
        "Revision loops are capped at two iterations to avoid infinite cycles.\n",
        encoding="utf-8",
    )
    return corpus


def test_chunk_text_validation_and_overlap() -> None:
    with pytest.raises(ValueError, match="empty"):
        chunk_text("   ")
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("hello world", chunk_size=10, overlap=10)

    chunks = chunk_text("abcdefghij" * 3, chunk_size=12, overlap=4)
    assert len(chunks) >= 3
    assert chunks[0][-4:] == chunks[1][:4]


def test_ingest_and_chroma_search_on_fixture_corpus(tmp_path: Path) -> None:
    corpus_dir = _write_fixture_corpus(tmp_path)
    chroma_dir = tmp_path / "chroma"

    docs = load_documents(corpus_dir)
    assert [d.source_id for d in docs] == ["01_sqlite.md", "02_bm25.txt", "03_critic.md"]
    assert docs[0].title == "SQLite Checkpointing"
    assert docs[1].title == "02_bm25"

    indexed = ingest_corpus(corpus_dir=corpus_dir, chroma_dir=chroma_dir)
    assert indexed == 3

    # Re-ingesting the same corpus should be idempotent (no duplicate chunks).
    indexed_again = ingest_corpus(corpus_dir=corpus_dir, chroma_dir=chroma_dir)
    assert indexed_again == 3

    retriever = ChromaRetriever(chroma_dir=chroma_dir)
    assert retriever.collection.count() == 3

    results = retriever.search("SQLite checkpointer thread_id resume", k=2)
    assert len(results) == 2
    assert results[0].source_id == "01_sqlite.md"
    assert results[0].score > 0.0


def test_chroma_search_validates_inputs(tmp_path: Path) -> None:
    retriever = ChromaRetriever(chroma_dir=tmp_path / "empty_chroma")
    assert retriever.search("anything", k=2) == []

    with pytest.raises(ValueError, match="empty"):
        retriever.search("   ", k=2)
    with pytest.raises(ValueError, match="k must be > 0"):
        retriever.search("valid query", k=0)
