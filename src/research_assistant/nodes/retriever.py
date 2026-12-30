"""Retriever node: executes the retrieval tool for each planned sub-question."""

from __future__ import annotations

from typing import Any

from research_assistant.retrieval import Retriever
from research_assistant.state import AgentState, NodeFn, Passage, append_trace, dedupe_passages


def make_retriever_node(
    retriever: Retriever,
    top_k: int = 3,
) -> NodeFn:
    """Create the retriever node bound to a Retriever implementation."""
    if top_k <= 0:
        raise ValueError("top_k must be > 0")

    def retriever_node(state: AgentState) -> dict[str, Any]:
        queries = state.get("plan") or [state["question"]]
        collected: list[Passage] = []
        for query in queries:
            collected.extend(retriever.search(query, k=top_k))

        merged = dedupe_passages(state.get("retrieved", []), collected)
        return {
            "retrieved": merged,
            "error": None,
            "failed_node": None,
            "trace": append_trace(
                state,
                node="retriever",
                status="ok",
                detail=f"{len(merged)} unique passage(s) from {len(queries)} query(s)",
            ),
        }

    return retriever_node
