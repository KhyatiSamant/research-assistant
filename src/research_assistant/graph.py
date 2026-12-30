"""LangGraph wiring: nodes, conditional routing, bounded retries, and SQLite persistence."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from research_assistant.llm import LLMClient
from research_assistant.nodes import (
    failure_node,
    make_critic_node,
    make_finalizer_node,
    make_planner_node,
    make_retriever_node,
    make_writer_node,
)
from research_assistant.retrieval import Retriever
from research_assistant.state import AgentState, NodeFn, append_trace


def _guard_node(node_name: str, fn: NodeFn) -> NodeFn:
    """Capture node exceptions into state so graph edges can route retries cleanly."""

    def guarded(state: AgentState) -> dict[str, Any]:
        try:
            return fn(state)
        except Exception as exc:
            return {
                "error": str(exc),
                "failed_node": node_name,
                "trace": append_trace(state, node=node_name, status="retry", detail=str(exc)),
            }

    return guarded


def _retry_node(state: AgentState) -> dict[str, Any]:
    """Increment retry_count before routing back to the failed node."""
    return {"retry_count": state.get("retry_count", 0) + 1}


def build_graph(
    llm: LLMClient,
    retriever: Retriever,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    *,
    max_revisions: int = 2,
    max_retries: int = 2,
    top_k: int = 3,
    interrupt_before: list[str] | None = None,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Compile the research-assistant StateGraph with bounded retries and critic loop."""
    builder: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(AgentState)

    builder.add_node("planner", _guard_node("planner", make_planner_node(llm)))
    builder.add_node("retriever", _guard_node("retriever", make_retriever_node(retriever, top_k)))
    builder.add_node("writer", _guard_node("writer", make_writer_node(llm)))
    builder.add_node("critic", _guard_node("critic", make_critic_node(llm)))
    builder.add_node("retry", _retry_node)
    builder.add_node("finalizer", make_finalizer_node(max_revisions=max_revisions))
    builder.add_node("failure", failure_node)

    def route_after(next_node: str) -> Callable[[AgentState], str]:
        def _router(state: AgentState) -> str:
            if state.get("error"):
                if state.get("retry_count", 0) < max_retries:
                    return "retry"
                return "failure"
            return next_node

        return _router

    def route_after_critic(state: AgentState) -> str:
        if state.get("error"):
            if state.get("retry_count", 0) < max_retries:
                return "retry"
            return "failure"
        critique = state.get("critique")
        if (
            critique is not None
            and critique.decision == "revise"
            and state.get("revision_count", 0) < max_revisions
        ):
            return "writer"
        return "finalizer"

    def route_from_retry(state: AgentState) -> str:
        target = state.get("failed_node")
        if target in ("planner", "retriever", "writer", "critic"):
            return target
        return "failure"

    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        route_after("retriever"),
        {"retriever": "retriever", "retry": "retry", "failure": "failure"},
    )
    builder.add_conditional_edges(
        "retriever",
        route_after("writer"),
        {"writer": "writer", "retry": "retry", "failure": "failure"},
    )
    builder.add_conditional_edges(
        "writer",
        route_after("critic"),
        {"critic": "critic", "retry": "retry", "failure": "failure"},
    )
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {"writer": "writer", "finalizer": "finalizer", "retry": "retry", "failure": "failure"},
    )
    builder.add_conditional_edges(
        "retry",
        route_from_retry,
        {
            "planner": "planner",
            "retriever": "retriever",
            "writer": "writer",
            "critic": "critic",
            "failure": "failure",
        },
    )
    builder.add_edge("finalizer", END)
    builder.add_edge("failure", END)

    return builder.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)
