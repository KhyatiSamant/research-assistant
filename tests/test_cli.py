"""Tests for Stage 5: CLI commands, formatting, diagram export, and thread resume."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from research_assistant.cli import format_result, main, render_mermaid, run_ask
from research_assistant.config import Settings
from research_assistant.llm import FakeLLM
from research_assistant.retrieval import StaticRetriever
from research_assistant.state import Passage, TraceEntry


def test_diagram_command_outputs_mermaid() -> None:
    buf = io.StringIO()
    code = main(["diagram"], stdout=buf)
    assert code == 0
    mermaid = buf.getvalue()
    for node_name in ("planner", "retriever", "writer", "critic", "retry", "finalizer", "failure"):
        assert node_name in mermaid
    assert mermaid == render_mermaid() + "\n"


def test_ingest_cli_command(tmp_path: Path) -> None:
    corpus = tmp_path / "docs"
    corpus.mkdir()
    (corpus / "note.md").write_text("# Note\n\nLangGraph persists state.", encoding="utf-8")
    chroma = tmp_path / "chroma"

    buf = io.StringIO()
    code = main(
        ["ingest", "--corpus-dir", str(corpus), "--chroma-dir", str(chroma)],
        stdout=buf,
    )
    assert code == 0
    assert "Indexed 1 chunk(s)" in buf.getvalue()


def test_run_ask_and_resume_completed_thread(tmp_path: Path) -> None:
    db_path = str(tmp_path / "cli_state.sqlite")
    settings = Settings(provider="fake", db_path=db_path)
    retriever = StaticRetriever(
        {"what is react?": [Passage(source_id="01_react.md", text="ReAct uses tools.", score=0.9)]}
    )
    llm = FakeLLM(
        responses=[
            '["What is ReAct?"]',
            "ReAct interleaves reasoning and tool calls [01_react.md].",
            '{"decision": "approve", "reasons": []}',
        ]
    )

    result = run_ask(
        question="What is ReAct?",
        thread_id="t1",
        resume=False,
        settings=settings,
        llm=llm,
        retriever=retriever,
    )
    formatted = format_result(result)
    assert "=== Answer ===" in formatted
    assert "01_react.md" in formatted
    assert "=== Trace ===" in formatted

    # Resuming an already-completed thread returns the persisted result without calling LLM.
    resumed = run_ask(
        question=None,
        thread_id="t1",
        resume=True,
        settings=settings,
        llm=FakeLLM(responses=[]),
        retriever=retriever,
    )
    assert resumed["final_answer"] == result["final_answer"]

    with pytest.raises(ValueError, match="No saved checkpoint"):
        run_ask(
            question=None,
            thread_id="missing-thread",
            resume=True,
            settings=settings,
            llm=FakeLLM(responses=[]),
            retriever=retriever,
        )


def test_format_result_displays_low_confidence_banner() -> None:
    text = format_result(
        {
            "final_answer": "Best effort.",
            "low_confidence": True,
            "retrieved": [],
            "trace": [TraceEntry(node="finalizer", status="ok", detail="low_confidence=True")],
        }
    )
    assert "[LOW CONFIDENCE" in text
    assert "Best effort." in text
