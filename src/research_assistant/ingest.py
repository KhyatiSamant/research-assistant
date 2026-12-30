"""Corpus loader, text chunker, and idempotent Chroma ingestion script.

Run directly (`python -m research_assistant.ingest`) to index local markdown
and text documents into the configured Chroma directory.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from chromadb.api.types import Metadata

from research_assistant.config import load_settings
from research_assistant.retrieval import ChromaRetriever

SUPPORTED_EXTENSIONS = {".md", ".txt"}


@dataclass(frozen=True, slots=True)
class RawDocument:
    """A source file read from the local corpus directory."""

    source_id: str
    title: str
    text: str


def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip() or fallback
    return fallback


def load_documents(corpus_dir: Path) -> list[RawDocument]:
    """Load all `.md` and `.txt` files from `corpus_dir` in sorted order."""
    if not corpus_dir.exists() or not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    docs: list[RawDocument] = []
    files = sorted(
        p for p in corpus_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for path in files:
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        source_id = path.relative_to(corpus_dir).as_posix()
        title = _extract_title(content, fallback=path.stem)
        docs.append(RawDocument(source_id=source_id, title=title, text=content))
    return docs


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 80) -> list[str]:
    """Split text into overlapping character windows for retrieval."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("text must not be empty")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(cleaned):
            break
        start += step
    return chunks


def ingest_corpus(
    corpus_dir: Path,
    chroma_dir: Path,
    collection_name: str = "research_docs",
    chunk_size: int = 450,
    overlap: int = 80,
) -> int:
    """Chunk and upsert all corpus documents into Chroma, returning chunk count."""
    docs = load_documents(corpus_dir)
    retriever = ChromaRetriever(chroma_dir=chroma_dir, collection_name=collection_name)

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[Metadata] = []

    for doc in docs:
        chunks = chunk_text(doc.text, chunk_size=chunk_size, overlap=overlap)
        for idx, chunk in enumerate(chunks):
            ids.append(f"{doc.source_id}::chunk_{idx}")
            documents.append(chunk)
            metadatas.append(
                {
                    "source_id": doc.source_id,
                    "title": doc.title,
                    "chunk_index": idx,
                }
            )

    if ids:
        retriever.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(ids)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for indexing a local document folder into Chroma."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Ingest local markdown/text docs into Chroma.")
    parser.add_argument("--corpus-dir", default=settings.corpus_dir, help="Source docs directory.")
    parser.add_argument("--chroma-dir", default=settings.chroma_dir, help="Chroma storage path.")
    args = parser.parse_args(argv)

    count = ingest_corpus(corpus_dir=Path(args.corpus_dir), chroma_dir=Path(args.chroma_dir))
    print(f"Indexed {count} chunk(s) from {args.corpus_dir} into {args.chroma_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
