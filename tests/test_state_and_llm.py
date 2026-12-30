"""Unit tests for Stage 1: config, state helpers, and FakeLLM."""

from __future__ import annotations

import pytest

from research_assistant.config import Settings, load_settings
from research_assistant.llm import FakeLLM, OpenAICompatClient, build_llm_client
from research_assistant.state import Passage, append_trace, dedupe_passages, initial_state


def test_initial_state_validates_question_and_sets_defaults() -> None:
    with pytest.raises(ValueError, match="question"):
        initial_state("   ")

    state = initial_state("  How do vector indexes work?  ")
    assert state["question"] == "How do vector indexes work?"
    assert state["plan"] == []
    assert state["retrieved"] == []
    assert state["revision_count"] == 0
    assert state["low_confidence"] is False
    assert state["trace"] == []


def test_append_trace_is_non_mutating() -> None:
    state = initial_state("What is RAG?")
    updated_trace = append_trace(state, node="planner", status="ok", detail="2 sub-questions")

    assert state["trace"] == []
    assert len(updated_trace) == 1
    assert updated_trace[0].node == "planner"
    assert updated_trace[0].status == "ok"


def test_dedupe_passages_keeps_highest_score_and_sorts() -> None:
    p1_low = Passage(source_id="doc1", text="chunk a", score=0.4)
    p1_high = Passage(source_id="doc1", text="chunk a", score=0.9)
    p2 = Passage(source_id="doc2", text="chunk b", score=0.7)

    result = dedupe_passages([p1_low], [p1_high, p2])
    assert [p.source_id for p in result] == ["doc1", "doc2"]
    assert result[0].score == 0.9


def test_fake_llm_replays_responses_and_raises_scripted_errors() -> None:
    fake = FakeLLM(responses=[RuntimeError("transient timeout"), "recovered"])

    with pytest.raises(RuntimeError, match="transient timeout"):
        fake.complete("sys", "first")

    assert fake.complete("sys", "second") == "recovered"
    assert len(fake.calls) == 2
    assert fake.calls[1].user_prompt == "second"

    with pytest.raises(RuntimeError, match="FakeLLM exhausted"):
        fake.complete("sys", "third")


def test_config_and_openai_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESEARCH_PROVIDER", "invalid")
    with pytest.raises(ValueError, match="Unsupported RESEARCH_PROVIDER"):
        load_settings()

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAICompatClient(base_url="https://api.openai.com/v1", api_key="  ", model="gpt-4o-mini")

    with pytest.raises(ValueError, match="FakeLLM requires scripted responses"):
        build_llm_client(Settings(provider="fake"))
