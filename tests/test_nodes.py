"""Unit tests for Stage 3: individual node modules using FakeLLM and StaticRetriever."""

from __future__ import annotations

import pytest

from research_assistant.llm import FakeLLM
from research_assistant.nodes import (
    failure_node,
    make_critic_node,
    make_finalizer_node,
    make_planner_node,
    make_retriever_node,
    make_writer_node,
)
from research_assistant.retrieval import StaticRetriever
from research_assistant.state import CritiqueResult, Passage, initial_state


def test_planner_node_parses_json_and_fenced_output() -> None:
    llm = FakeLLM(responses=['```json\n["What is ReAct?", "How are loops bounded?"]\n```'])
    node = make_planner_node(llm)
    state = initial_state("Explain ReAct and loop bounds.")

    update = node(state)
    assert update["plan"] == ["What is ReAct?", "How are loops bounded?"]
    assert update["trace"][-1].node == "planner"
    assert update["trace"][-1].status == "ok"


def test_retriever_node_queries_each_subquestion_and_dedupes() -> None:
    p1 = Passage(source_id="01_react.md", text="ReAct interleaves reasoning and tools.", score=0.9)
    p2 = Passage(source_id="06_critic.md", text="Cap revision loops at 2.", score=0.8)
    retriever = StaticRetriever({"q1": [p1], "q2": [p1, p2]})

    state = initial_state("Explain ReAct")
    state["plan"] = ["q1", "q2"]

    node = make_retriever_node(retriever, top_k=2)
    update = node(state)
    assert [p.source_id for p in update["retrieved"]] == ["01_react.md", "06_critic.md"]
    assert update["trace"][-1].node == "retriever"


def test_writer_node_drafts_and_increments_revision_only_on_critique() -> None:
    llm = FakeLLM(
        responses=[
            "Initial draft [01_react.md].",
            "Revised draft [01_react.md] [06_critic.md].",
        ]
    )
    node = make_writer_node(llm)
    state = initial_state("Explain ReAct")
    state["retrieved"] = [Passage(source_id="01_react.md", text="ReAct facts.", score=0.9)]

    first = node(state)
    assert first["draft"] == "Initial draft [01_react.md]."
    assert first["revision_count"] == 0

    state["draft"] = first["draft"]
    state["critique"] = CritiqueResult(decision="revise", reasons=["Add loop bound citation."])
    second = node(state)
    assert second["revision_count"] == 1
    assert "Add loop bound citation." in llm.calls[1].user_prompt


def test_critic_node_parses_structured_verdict_and_rejects_bad_json() -> None:
    llm = FakeLLM(responses=['{"decision": "approve", "reasons": []}'])
    node = make_critic_node(llm)
    state = initial_state("Explain ReAct")
    state["draft"] = "Answer [01_react.md]."

    update = node(state)
    assert update["critique"] == CritiqueResult(decision="approve", reasons=[])

    bad_llm = FakeLLM(responses=["not json"])
    with pytest.raises(ValueError):
        make_critic_node(bad_llm)(state)


def test_finalizer_and_failure_nodes() -> None:
    finalizer = make_finalizer_node(max_revisions=2)

    approved_state = initial_state("Q")
    approved_state["draft"] = "Good answer."
    approved_state["critique"] = CritiqueResult(decision="approve", reasons=[])
    assert finalizer(approved_state)["low_confidence"] is False

    capped_state = initial_state("Q")
    capped_state["draft"] = "Best effort."
    capped_state["revision_count"] = 2
    capped_state["critique"] = CritiqueResult(decision="revise", reasons=["Still missing source"])
    res = finalizer(capped_state)
    assert res["low_confidence"] is True
    assert res["final_answer"] == "Best effort."

    failed_state = initial_state("Q")
    failed_state["failed_node"] = "writer"
    failed_state["error"] = "timeout"
    fail_res = failure_node(failed_state)
    assert fail_res["low_confidence"] is True
    assert "writer" in fail_res["final_answer"]
    assert fail_res["trace"][-1].status == "failed"
