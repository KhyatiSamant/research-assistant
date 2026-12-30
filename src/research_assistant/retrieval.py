"""Retrieval interface and local Chroma implementation.

Keeping retrieval behind a tiny `Retriever` protocol (`search(query, k) -> list[Passage]`)
lets the graph swap Chroma for an MCP server or external RAG service later without
changing node logic.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

import chromadb
import numpy as np
from chromadb.api.models.Collection import Collection
from chromadb.api.types import Embeddable, EmbeddingFunction, Embeddings

from research_assistant.state import Passage

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Retriever(Protocol):
    """Minimal retrieval tool interface used by the retriever node."""

    def search(self, query: str, k: int = 3) -> list[Passage]:
        """Return up to k relevant passages ordered by descending relevance."""
        ...


class HashingEmbeddingFunction(EmbeddingFunction[Embeddable]):
    """Deterministic offline embedding function using hashed token + trigram features.

    Avoids downloading ONNX/HF model weights during offline tests and CI while still
    exercising real Chroma vector indexing and cosine/L2 similarity queries.
    """

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("embedding dimension must be > 0")
        self._dim = dim

    @staticmethod
    def name() -> str:
        """Identify this embedding function for Chroma's configuration check."""
        return "hashing"

    def __call__(self, input: Embeddable) -> Embeddings:
        return [self._embed_one(str(text)) for text in input]

    def _embed_one(self, text: str) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
        vec = [0.0] * self._dim
        lowered = text.lower()
        tokens = _TOKEN_RE.findall(lowered)
        features = list(tokens)
        for token in tokens:
            if len(token) >= 3:
                features.extend(token[i : i + 3] for i in range(len(token) - 2))
        if not features:
            return np.zeros(self._dim, dtype=np.float32)

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        arr = np.asarray(vec, dtype=np.float32)
        norm = float(math.sqrt(float(np.dot(arr, arr))))
        if norm > 0.0:
            arr = arr / norm
        return arr


class ChromaRetriever:
    """Local Chroma-backed implementation of the `Retriever` protocol."""

    def __init__(
        self,
        chroma_dir: str | Path,
        collection_name: str = "research_docs",
        embedding_fn: EmbeddingFunction[Embeddable] | None = None,
    ) -> None:
        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._embedding_fn: EmbeddingFunction[Embeddable] = (
            embedding_fn if embedding_fn is not None else HashingEmbeddingFunction()
        )
        self._collection: Collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embedding_fn,
        )

    @property
    def collection(self) -> Collection:
        """Expose the underlying Chroma collection for ingestion."""
        return self._collection

    def search(self, query: str, k: int = 3) -> list[Passage]:
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("search query must not be empty")
        if k <= 0:
            raise ValueError("k must be > 0")

        total = self._collection.count()
        if total == 0:
            return []

        n_results = min(k, total)
        raw = self._collection.query(
            query_texts=[cleaned],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        passages: list[Passage] = []
        for doc, meta, dist in zip(docs, metas, distances, strict=False):
            meta_dict = cast(dict[str, object], meta or {})
            source_id = str(meta_dict.get("source_id", "unknown"))
            title = str(meta_dict.get("title", ""))
            # Convert Chroma distance (lower is closer) to bounded (0, 1] similarity.
            score = round(1.0 / (1.0 + max(0.0, float(dist))), 4)
            passages.append(Passage(source_id=source_id, text=str(doc), score=score, title=title))
        return passages


class StaticRetriever:
    """In-memory deterministic retriever useful for node unit tests."""

    def __init__(self, passages_by_query: dict[str, Sequence[Passage]]) -> None:
        self._passages_by_query = {key.lower(): list(val) for key, val in passages_by_query.items()}

    def search(self, query: str, k: int = 3) -> list[Passage]:
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("search query must not be empty")
        if k <= 0:
            raise ValueError("k must be > 0")
        hits = self._passages_by_query.get(cleaned.lower(), [])
        return list(hits[:k])
