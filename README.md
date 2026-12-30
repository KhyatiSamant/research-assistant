# Research Assistant (LangGraph + Chroma + SQLite)

A local, testable **multi-node LangGraph research assistant** that decomposes a question into sub-questions, retrieves supporting passages from a local Chroma vector store, drafts a cited answer, critiques every claim in a bounded revision loop, and persists state to SQLite for thread-based resume.

## Architecture

Generated directly from the compiled LangGraph via `python -m research_assistant diagram`:

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	retriever(retriever)
	writer(writer)
	critic(critic)
	retry(retry)
	finalizer(finalizer)
	failure(failure)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	critic -.-> failure;
	critic -.-> finalizer;
	critic -.-> retry;
	critic -.-> writer;
	planner -.-> failure;
	planner -.-> retriever;
	planner -.-> retry;
	retriever -.-> failure;
	retriever -.-> retry;
	retriever -.-> writer;
	retry -.-> critic;
	retry -.-> failure;
	retry -.-> planner;
	retry -.-> retriever;
	retry -.-> writer;
	writer -.-> critic;
	writer -.-> failure;
	writer -.-> retry;
	failure --> __end__;
	finalizer --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### Nodes
- **`planner`** ([planner.py](src/research_assistant/nodes/planner.py)): Breaks the user's `question` into 1–4 concise search sub-questions (`plan`).
- **`retriever`** ([retriever.py](src/research_assistant/nodes/retriever.py)): Calls `Retriever.search(query, k)` for each sub-question and deduplicates results into `retrieved`.
- **`writer`** ([writer.py](src/research_assistant/nodes/writer.py)): Drafts (or revises) an answer grounded in `retrieved` passages, citing `[source_id]`s. Increments `revision_count` when revising on critic feedback.
- **`critic`** ([critic.py](src/research_assistant/nodes/critic.py)): Verifies that claims in `draft` are supported by `retrieved` passages and returns a structured `CritiqueResult(decision="approve" | "revise", reasons=[...])`.
- **`retry`** ([graph.py](src/research_assistant/graph.py)): Increments `retry_count` when a guarded node catches an exception and routes back to `failed_node`.
- **`finalizer`** ([finalizer.py](src/research_assistant/nodes/finalizer.py)): Sets `final_answer` from `draft` and marks `low_confidence=True` if the critic still requested revisions at `revision_count >= max_revisions`.
- **`failure`** ([finalizer.py](src/research_assistant/nodes/finalizer.py)): Graceful terminal node reached when a node exhausts `max_retries`; records the error in `trace` and sets `low_confidence=True`.

### Edges & Routing
- `START -> planner -> retriever -> writer -> critic` on the happy path.
- After **`critic`**:
  - `approve` -> `finalizer -> END`
  - `revise` with `revision_count < max_revisions` (default `2`) -> `writer`
  - `revise` with `revision_count >= max_revisions` -> `finalizer` (`low_confidence=True`) -> `END`
- **Error & Retry Policy**: `planner`, `retriever`, `writer`, and `critic` are wrapped in `_guard_node`. Any exception sets `error` and `failed_node`, routing to `retry` while `retry_count < max_retries` (default `2`), or to `failure -> END` once exhausted.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

## How to Run

### 1. Index the sample corpus (12 docs in `data/corpus/`)
```bash
python -m research_assistant ingest
```

### 2. Ask a question with a local Ollama model (free, no API key)
Ensure Ollama is running (`ollama serve` and `ollama pull llama3.2`), then:
```bash
# Windows PowerShell:
$env:RESEARCH_PROVIDER="ollama"
python -m research_assistant ask "How does LangGraph handle retries and critic loops?" --thread t1

# macOS/Linux:
RESEARCH_PROVIDER=ollama python -m research_assistant ask "How does LangGraph handle retries and critic loops?" --thread t1
```

### 3. Resume a saved thread from SQLite
```bash
python -m research_assistant ask --thread t1 --resume
```

### 4. Export the Mermaid diagram
```bash
python -m research_assistant diagram
```

## How to Test (100% Offline, No API Keys)

```bash
make test lint
```
Or run directly:
```bash
python -m ruff check src tests
python -m ruff format --check src tests
python -m mypy src tests
python -m pytest -v
```

Verified output on this repo:
- `ruff check src tests` -> `All checks passed!`
- `ruff format --check src tests` -> `20 files already formatted`
- `mypy src tests` -> `Success: no issues found in 20 source files`
- `pytest -v` -> `22 passed in 3.18s` (covering state helpers, Chroma fixture ingestion/search, all node modules with `FakeLLM`, graph routing/retries/checkpoint resume, and CLI commands)

## Design Decisions
- **Thin `LLMClient` & `Retriever` protocols**: Every node depends only on `LLMClient.complete` and `Retriever.search`, enabling deterministic offline tests via `FakeLLM` and `StaticRetriever` while supporting `OllamaClient`, `OpenAICompatClient`, and `ChromaRetriever` (or a future MCP server).
- **Offline `HashingEmbeddingFunction`**: Chroma's default embedder downloads ONNX weights on first use; a 128-dim hashed token+trigram embedder keeps the entire test suite and CI offline with zero model downloads.
- **SQLite Checkpointing**: `SqliteSaver` persists state per `thread_id` after every super-step so interrupted runs can resume without re-running completed nodes.

## Known Limitations
- `HashingEmbeddingFunction` relies on lexical/trigram overlap rather than dense semantic embeddings; for higher recall on paraphrases, plug in a local embedding model (e.g., Ollama embeddings).
- `SqliteSaver` is intended for single-process local persistence; distributed deployments would swap to Postgres checkpointing.
- Citation verification is performed by the LLM critic rather than a deterministic regex check against `retrieved` source IDs.
