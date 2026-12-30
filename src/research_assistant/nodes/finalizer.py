"""Finalizer and graceful failure terminal nodes."""

from __future__ import annotations

from typing import Any

from research_assistant.state import AgentState, NodeFn, append_trace


def make_finalizer_node(max_revisions: int = 2) -> NodeFn:
    """Create the finalizer node that marks low confidence if revisions were exhausted."""

    def finalizer_node(state: AgentState) -> dict[str, Any]:
        critique = state.get("critique")
        revision_count = state.get("revision_count", 0)
        low_confidence = (
            critique is not None
            and critique.decision == "revise"
            and revision_count >= max_revisions
        )
        return {
            "final_answer": state.get("draft", ""),
            "low_confidence": low_confidence,
            "error": None,
            "failed_node": None,
            "trace": append_trace(
                state,
                node="finalizer",
                status="ok",
                detail=f"low_confidence={low_confidence}",
            ),
        }

    return finalizer_node


def failure_node(state: AgentState) -> dict[str, Any]:
    """Graceful terminal node when a node exhausts its bounded retry budget."""
    failed_node = state.get("failed_node") or "unknown"
    error = state.get("error") or "unknown error"
    message = f"Run stopped after retries in '{failed_node}': {error}"
    return {
        "final_answer": message,
        "low_confidence": True,
        "trace": append_trace(
            state,
            node="failure",
            status="failed",
            detail=message,
        ),
    }
