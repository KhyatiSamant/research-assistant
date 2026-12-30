"""Integration tests for Stage 4: routing, critic loops, retries, failure, and resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver

from research_assistant.graph import build_graph
from research_assistant.llm import FakeLLM
from research_assistant.retrieval import StaticRetriever
from research_assistant.state import Passage, initial_state


def _sample_retriever() -> StaticRetriever:
    p1 = Passage(source_id="01_react.md", text="ReAct interleaves reasoning and tools.", score=0.9)
    p2 = Passage(source_id="06_critic.md", text="Critic loops are capped at 2.", score=0.85)
    return StaticRetriever({"what is react?": [p1], "how are loops bounded?": [p2]})


def test_approve_first_time() -> None:
    llm = FakeLLM(
        responses=[
            '["What is ReAct?"]',
            "ReAct interleaves reasoning and tools [01_react.md].",
            '{"decision": "approve", "reasons": []}',
        ]
    )
    graph = build_graph(llm, _sample_retriever())
    result: dict[str, Any] = graph.invoke(initial_state("What is ReAct?"))

    assert result["final_answer"] == "ReAct interleaves reasoning and tools [01_react.md]."
    assert result["low_confidence"] is False
    assert result["revision_count"] == 0
    assert [t.node for t in result["trace"]] == [
        "planner",
        "retriever",
        "writer",
        "critic",
        "finalizer",
    ]


def test_revise_once_then_approve() -> None:
    llm = FakeLLM(
        responses=[
            '["What is ReAct?", "How are loops bounded?"]',
            "ReAct uses tools.",
            '{"decision": "revise", "reasons": ["Missing source_id citations."]}',
            "ReAct uses tools [01_react.md] with bounded loops [06_critic.md].",
            '{"decision": "approve", "reasons": []}',
        ]
    )
    graph = build_graph(llm, _sample_retriever(), max_revisions=2)
    result: dict[str, Any] = graph.invoke(initial_state("Explain ReAct"))

    assert result["revision_count"] == 1
    assert result["low_confidence"] is False
    assert "[01_react.md]" in result["final_answer"]


def test_revise_limit_reached_sets_low_confidence() -> None:
    llm = FakeLLM(
        responses=[
            '["What is ReAct?"]',
            "Draft 0",
            '{"decision": "revise", "reasons": ["Needs citation"]}',
            "Draft 1",
            '{"decision": "revise", "reasons": ["Still unsupported"]}',
            "Draft 2",
            '{"decision": "revise", "reasons": ["Still unsupported"]}',
        ]
    )
    graph = build_graph(llm, _sample_retriever(), max_revisions=2)
    result: dict[str, Any] = graph.invoke(initial_state("Explain ReAct"))

    assert result["revision_count"] == 2
    assert result["low_confidence"] is True
    assert result["final_answer"] == "Draft 2"


def test_node_failure_then_recovery_and_exhausted_failure() -> None:
    # Transient failure in writer recovers on retry 1.
    recovering_llm = FakeLLM(
        responses=[
            '["What is ReAct?"]',
            RuntimeError("temporary network blip"),
            "Recovered draft [01_react.md].",
            '{"decision": "approve", "reasons": []}',
        ]
    )
    graph = build_graph(recovering_llm, _sample_retriever(), max_retries=2)
    recovered: dict[str, Any] = graph.invoke(initial_state("What is ReAct?"))

    assert recovered["retry_count"] == 1
    assert recovered["low_confidence"] is False
    assert recovered["final_answer"] == "Recovered draft [01_react.md]."
    assert any(t.node == "writer" and t.status == "retry" for t in recovered["trace"])

    # Persistent failures beyond max_retries route to graceful failure node.
    failing_llm = FakeLLM(
        responses=[
            RuntimeError("down 1"),
            RuntimeError("down 2"),
            RuntimeError("down 3"),
        ]
    )
    fail_graph = build_graph(failing_llm, _sample_retriever(), max_retries=2)
    failed: dict[str, Any] = fail_graph.invoke(initial_state("What is ReAct?"))

    assert failed["low_confidence"] is True
    assert "planner" in failed["final_answer"]
    assert failed["trace"][-1].node == "failure"
    assert failed["trace"][-1].status == "failed"


def test_resume_from_sqlite_checkpoint(tmp_path: Path) -> None:
    db_path = str(tmp_path / "checkpoints.sqlite")
    config: RunnableConfig = {"configurable": {"thread_id": "thread-42"}}
    retriever = _sample_retriever()

    # Phase 1: run planner + retriever, pause before writer.
    llm_phase1 = FakeLLM(responses=['["What is ReAct?"]'])
    with SqliteSaver.from_conn_string(db_path) as saver:
        graph1 = build_graph(llm_phase1, retriever, checkpointer=saver, interrupt_before=["writer"])
        graph1.invoke(initial_state("What is ReAct?"), config=config)
        snapshot = graph1.get_state(config)
        assert snapshot.next == ("writer",)
        assert snapshot.values["plan"] == ["What is ReAct?"]
        assert len(snapshot.values["retrieved"]) == 1

    # Phase 2: new graph instance resumes from SQLite without re-running planner/retriever.
    llm_phase2 = FakeLLM(
        responses=[
            "Resumed draft [01_react.md].",
            '{"decision": "approve", "reasons": []}',
        ]
    )
    with SqliteSaver.from_conn_string(db_path) as saver:
        graph2 = build_graph(llm_phase2, retriever, checkpointer=saver)
        resumed: dict[str, Any] = graph2.invoke(None, config=config)

    assert resumed["final_answer"] == "Resumed draft [01_react.md]."
    assert resumed["low_confidence"] is False
    assert [t.node for t in resumed["trace"]] == [
        "planner",
        "retriever",
        "writer",
        "critic",
        "finalizer",
    ]
