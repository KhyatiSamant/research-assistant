"""Command-line interface for running, resuming, ingesting, and inspecting the graph."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, TextIO

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver

from research_assistant.config import Settings, load_settings
from research_assistant.graph import build_graph
from research_assistant.ingest import ingest_corpus
from research_assistant.llm import FakeLLM, LLMClient, build_llm_client
from research_assistant.retrieval import ChromaRetriever, StaticRetriever
from research_assistant.state import Passage, TraceEntry, initial_state


def format_result(result: dict[str, Any]) -> str:
    """Format final answer, cited sources, and execution trace for terminal output."""
    lines: list[str] = ["=== Answer ==="]
    if result.get("low_confidence"):
        lines.append("[LOW CONFIDENCE: revision limit reached or run failed]")
    lines.append(str(result.get("final_answer", "")).strip() or "(empty)")

    lines.append("\n=== Sources ===")
    retrieved: list[Passage] = list(result.get("retrieved", []))
    seen: set[str] = set()
    if not retrieved:
        lines.append("(none)")
    else:
        for passage in retrieved:
            if passage.source_id in seen:
                continue
            seen.add(passage.source_id)
            title = f" ({passage.title})" if passage.title else ""
            lines.append(f"- {passage.source_id}{title} [score={passage.score}]")

    lines.append("\n=== Trace ===")
    trace: list[TraceEntry] = list(result.get("trace", []))
    if not trace:
        lines.append("(none)")
    else:
        for idx, entry in enumerate(trace, start=1):
            detail = f" - {entry.detail}" if entry.detail else ""
            lines.append(f"{idx}. [{entry.status}] {entry.node}{detail}")
    return "\n".join(lines)


def run_ask(
    *,
    question: str | None,
    thread_id: str,
    resume: bool,
    settings: Settings,
    llm: LLMClient,
    retriever: ChromaRetriever | StaticRetriever,
) -> dict[str, Any]:
    """Execute or resume a research thread backed by SQLite checkpointing."""
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    with SqliteSaver.from_conn_string(settings.db_path) as saver:
        graph = build_graph(
            llm=llm,
            retriever=retriever,
            checkpointer=saver,
            max_revisions=settings.max_revisions,
            max_retries=settings.max_retries,
            top_k=settings.top_k,
        )
        if resume:
            snapshot = graph.get_state(config)
            if not snapshot.values:
                raise ValueError(f"No saved checkpoint found for thread_id={thread_id!r}")
            if not snapshot.next:
                return dict(snapshot.values)
            return dict(graph.invoke(None, config=config))

        if not question or not question.strip():
            raise ValueError("A non-empty question is required unless --resume is set")
        return dict(graph.invoke(initial_state(question), config=config))


def render_mermaid() -> str:
    """Return the compiled LangGraph topology as a Mermaid diagram."""
    dummy_llm = FakeLLM(responses=[])
    dummy_retriever = StaticRetriever({})
    graph = build_graph(dummy_llm, dummy_retriever)
    return str(graph.get_graph().draw_mermaid())


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="research_assistant",
        description="LangGraph research assistant with critic loop and SQLite persistence.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ask_p = sub.add_parser("ask", help="Ask a research question or resume a saved thread.")
    ask_p.add_argument("question", nargs="?", default=None, help="Research question to answer.")
    ask_p.add_argument("--thread", default="default", help="Thread ID for SQLite checkpointing.")
    ask_p.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted/saved run by --thread ID.",
    )

    ingest_p = sub.add_parser("ingest", help="Index local markdown/text files into Chroma.")
    ingest_p.add_argument("--corpus-dir", default=None, help="Override corpus directory.")
    ingest_p.add_argument("--chroma-dir", default=None, help="Override Chroma directory.")

    sub.add_parser("diagram", help="Print the compiled LangGraph Mermaid diagram.")
    return parser


def main(argv: list[str] | None = None, stdout: TextIO | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings()

    if args.command == "diagram":
        print(render_mermaid(), file=stdout)
        return 0

    if args.command == "ingest":
        corpus_dir = Path(args.corpus_dir or settings.corpus_dir)
        chroma_dir = Path(args.chroma_dir or settings.chroma_dir)
        count = ingest_corpus(corpus_dir=corpus_dir, chroma_dir=chroma_dir)
        print(f"Indexed {count} chunk(s) from {corpus_dir} into {chroma_dir}", file=stdout)
        return 0

    if args.command == "ask":
        retriever = ChromaRetriever(chroma_dir=settings.chroma_dir)
        if retriever.collection.count() == 0:
            ingest_corpus(
                corpus_dir=Path(settings.corpus_dir),
                chroma_dir=Path(settings.chroma_dir),
            )
        llm = build_llm_client(settings)
        result = run_ask(
            question=args.question,
            thread_id=args.thread,
            resume=bool(args.resume),
            settings=settings,
            llm=llm,
            retriever=retriever,
        )
        print(format_result(result), file=stdout)
        return 0

    parser.print_help(file=stdout)
    return 1
