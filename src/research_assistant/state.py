"""Typed graph state and immutable helper functions for state transitions.

Using TypedDict for AgentState matches LangGraph's native StateGraph contract,
while Pydantic models for Passages, CritiqueResult, and TraceEntry give strict
validation at node boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator


class NodeFn(Protocol):
    """Protocol for LangGraph node callables accepting AgentState by name."""

    def __call__(self, state: AgentState) -> dict[str, Any]: ...


class Passage(BaseModel):
    """A single retrieved text chunk with its originating document identifier."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    text: str
    score: float = 0.0
    title: str = ""

    @field_validator("source_id", "text")
    @classmethod
    def _require_non_empty(cls, value: str, info: object) -> str:
        cleaned = value.strip()
        if not cleaned:
            field_name = getattr(info, "field_name", "field")
            raise ValueError(f"Passage.{field_name} must not be empty")
        return cleaned


class CritiqueResult(BaseModel):
    """Structured verdict produced by the critic node."""

    model_config = ConfigDict(frozen=True)

    decision: Literal["approve", "revise"]
    reasons: list[str] = Field(default_factory=list)


class TraceEntry(BaseModel):
    """Append-only audit record of a node execution."""

    model_config = ConfigDict(frozen=True)

    node: str
    status: Literal["ok", "retry", "failed"]
    detail: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class AgentState(TypedDict):
    """Shared state passed between LangGraph nodes and persisted in SQLite."""

    question: str
    plan: list[str]
    retrieved: list[Passage]
    draft: str
    critique: CritiqueResult | None
    revision_count: int
    final_answer: str
    low_confidence: bool
    error: str | None
    retry_count: int
    failed_node: str | None
    trace: list[TraceEntry]


def initial_state(question: str) -> AgentState:
    """Create a validated starting state for a new research question."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("question must not be empty")

    return AgentState(
        question=cleaned,
        plan=[],
        retrieved=[],
        draft="",
        critique=None,
        revision_count=0,
        final_answer="",
        low_confidence=False,
        error=None,
        retry_count=0,
        failed_node=None,
        trace=[],
    )


def append_trace(
    state: AgentState,
    node: str,
    status: Literal["ok", "retry", "failed"],
    detail: str = "",
) -> list[TraceEntry]:
    """Return a new trace list with one appended entry, leaving input state untouched."""
    entry = TraceEntry(node=node, status=status, detail=detail)
    return [*state.get("trace", []), entry]


def dedupe_passages(
    existing: Sequence[Passage],
    incoming: Sequence[Passage],
) -> list[Passage]:
    """Merge passages by (source_id, text), keeping the highest relevance score."""
    merged: dict[tuple[str, str], Passage] = {}
    for passage in [*existing, *incoming]:
        key = (passage.source_id, passage.text)
        current = merged.get(key)
        if current is None or passage.score > current.score:
            merged[key] = passage
    return sorted(merged.values(), key=lambda p: p.score, reverse=True)
