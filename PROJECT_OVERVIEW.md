# Research Assistant — Project Overview

## 1. What We Built
**Research Assistant** (`research_assistant`) is a multi-node LangGraph agent application that answers research questions from a local document collection, verifies its own claims in a bounded critic loop, recovers from transient node failures, and persists execution state to SQLite so any run can be resumed by thread ID.

---

## 2. The Problem It Solves
Standard single-prompt RAG ("retrieve top-k chunks and generate an answer") breaks down in production in four common ways:
1. **Unverified hallucinations**: The writer model invents claims or citations not supported by retrieved text.
2. **Runaway loops**: Unbounded self-correction loops burn tokens or hang when a model disagrees with itself.
3. **Fragile external calls**: A single transient timeout or malformed JSON response from an LLM crashes the entire pipeline.
4. **No durability or auditability**: If a multi-step run stops mid-way, all progress is lost, and there is no trace showing which step failed or which sources backed the answer.

`research_assistant` solves these with a **typed state machine** (`planner -> retriever -> writer -> critic -> finalizer`) featuring:
- A **bounded critic loop** (`max_revisions=2`) that forces revisions until claims are grounded or flags `low_confidence=True`.
- **Bounded node retries** (`max_retries=2`) with a graceful `failure` node so transient errors recover automatically and persistent errors fail cleanly.
- **SQLite checkpointing** per `thread_id` so interrupted runs resume from the exact next node.
- **100% offline testability** via a deterministic `FakeLLM` and offline `HashingEmbeddingFunction`.

---

## 3. What It Does & How It Works

### Step-by-Step Execution Flow
1. **`planner`** ([planner.py](src/research_assistant/nodes/planner.py)): Breaks the user's question into 1–4 focused sub-questions (`plan`).
2. **`retriever`** ([retriever.py](src/research_assistant/nodes/retriever.py)): Calls `Retriever.search(query, k)` for each sub-question, deduplicates hits by `(source_id, text)`, and stores top passages in `retrieved`.
3. **`writer`** ([writer.py](src/research_assistant/nodes/writer.py)): Drafts an answer grounded in `retrieved` passages with `[source_id]` citations. If revising after critic feedback, increments `revision_count`.
4. **`critic`** ([critic.py](src/research_assistant/nodes/critic.py)): Audits `draft` against `retrieved` passages and returns `CritiqueResult(decision="approve" | "revise", reasons=[...])`.
5. **Conditional Routing** ([graph.py](src/research_assistant/graph.py)):
   - `approve` → `finalizer` (`low_confidence=False`) → `END`
   - `revise` with `revision_count < max_revisions` → back to `writer`
   - `revise` with `revision_count >= max_revisions` → `finalizer` (`low_confidence=True`) → `END`
6. **Retries & Failure** ([graph.py](src/research_assistant/graph.py), [finalizer.py](src/research_assistant/nodes/finalizer.py)): Every core node is wrapped in `_guard_node`. Exceptions are recorded in `error`/`failed_node` and routed through `retry` up to `max_retries`; exhausting retries routes to `failure` → `END`.
7. **Persistence & CLI** ([cli.py](src/research_assistant/cli.py)): `SqliteSaver` saves state after each super-step under `--thread <id>`, enabling `ask --thread <id> --resume`.

---

## 4. Tech Stack Used

| Layer | Technology / Version | Role |
|---|---|---|
| Language | Python 3.11+ | Core runtime with full type annotations |
| Orchestration | `langgraph==1.3.6` | `StateGraph`, conditional edges, Mermaid export |
| Persistence | `langgraph-checkpoint-sqlite==3.2.0` | Thread-keyed SQLite checkpointing & resume |
| Validation | `pydantic==2.14.4` | Frozen models (`Passage`, `CritiqueResult`, `TraceEntry`) & config bounds |
| Vector Store | `chromadb==1.5.9` | Local persistent collection + offline `HashingEmbeddingFunction` |
| HTTP Client | `httpx==0.28.1` | Minimal sync clients for `OllamaClient` and `OpenAICompatClient` |
| Quality & CI | `pytest==8.3.4`, `mypy==1.15.0`, `ruff==0.9.6` | Unit/integration tests, strict typing, lint & formatting, GitHub Actions |

---

## 5. Resources Used (Local & Zero-Cost)
- **Sample Knowledge Corpus**: 12 markdown documents on Agentic AI & RAG in [data/corpus/](data/corpus/) (indexed into 17 chunks in `.chroma/`).
- **Local LLM Runtime**: Ollama (`D:\Ollama\ollama.exe`) serving `qwen2.5:0.5b` (~397 MB) stored on D drive (`OLLAMA_MODELS=D:\ollama_models`) — zero API keys or token costs.
- **Storage**: Local Chroma directory (`D:\AgentState\.chroma`) and SQLite database (`D:\AgentState\research_state.sqlite`).
- **Offline Test Suite**: 22 `pytest` tests using `FakeLLM` and `StaticRetriever` / `ChromaRetriever` (runs with zero network access or API keys).

---

## 6. Verified Result Metrics

All metrics below come directly from re-runnable commands in `d:\AgentState`:

| Check / Run | Command | Observed Result |
|---|---|---|
| Linter | `python -m ruff check src tests` | `All checks passed!` |
| Formatter | `python -m ruff format --check src tests` | `20 files already formatted` |
| Static Type Check | `python -m mypy src tests` | `Success: no issues found in 20 source files` |
| Offline Test Suite | `python -m pytest -v` | `22 passed in 3.07s` |
| Corpus Ingestion | `python -m research_assistant ingest` | `Indexed 17 chunk(s) from data\corpus into .chroma` |
| Live Local Ollama Run (`qwen2.5:0.5b`) | `python -m research_assistant ask "How does LangGraph handle retries and critic loops?" --thread ollama-t2` | Completed in `1m12s`; 4 sub-questions, 5 unique passages, 1 critic retry recovered, `decision=approve`, `low_confidence=False` |
| Thread Resume | `python -m research_assistant ask --thread ollama-t2 --resume` | Loaded persisted state from `research_state.sqlite` without re-calling the LLM |
