# Design Notes & Interview Q&A

Ten technical questions an interviewer could ask about `research-assistant`, with answers grounded directly in the implementation.

---

### 1. Why did you use `TypedDict` for `AgentState` instead of a Pydantic `BaseModel` for everything?
`StateGraph(AgentState)` in LangGraph works natively with `TypedDict` so each node can return a partial `dict[str, Any]` update (e.g., `{"plan": plan, "trace": ...}`) rather than reconstructing the entire state object. Meanwhile, nested records (`Passage`, `CritiqueResult`, `TraceEntry` in `src/research_assistant/state.py`) are frozen Pydantic models so invalid data is rejected at node boundaries.

### 2. Why did you define a `NodeFn` `Protocol` instead of typing nodes as `Callable[[AgentState], dict[str, Any]]`?
In `langgraph==1.3.6`, `StateGraph.add_node` checks against `_Node[NodeInputT]` whose `__call__` expects `state` as a named parameter (`def __call__(self, state: AgentState)`). A `Callable[[AgentState], dict[str, Any]]` type alias has an anonymous positional-only argument, which fails `mypy --strict` overload resolution. Defining `NodeFn` as a `Protocol` in `src/research_assistant/state.py` gives strict type safety without `# type: ignore`.

### 3. How does the critic loop avoid infinite revisions?
In `src/research_assistant/nodes/writer.py`, `revision_count` increments only when `state["critique"]` exists with `decision == "revise"`. In `src/research_assistant/graph.py`, `route_after_critic` routes back to `writer` only while `revision_count < max_revisions` (default `2`). Once `revision_count >= max_revisions`, it routes to `finalizer`, which sets `low_confidence = True` so the user knows the draft was not approved within budget.

### 4. How are node failures and retries handled without crashing the process?
`build_graph` wraps `planner`, `retriever`, `writer`, and `critic` with `_guard_node` (`src/research_assistant/graph.py`). Any raised exception is caught and written to `state["error"]` and `state["failed_node"]`, with a `"retry"` `TraceEntry`. Conditional edges route to the `retry` node (incrementing `retry_count`) and back to `failed_node` while `retry_count < max_retries`; once exhausted, execution routes to `failure_node`, which returns a diagnostic `final_answer` and sets `low_confidence = True`.

### 5. How does thread persistence and `--resume` work?
`run_ask` in `src/research_assistant/cli.py` opens `SqliteSaver.from_conn_string(settings.db_path)` and passes `{"configurable": {"thread_id": thread_id}}` to LangGraph. After every super-step, LangGraph checkpoints state to SQLite. When `--resume` is passed, `graph.get_state(config)` inspects the saved snapshot: if `snapshot.next` is non-empty (paused or interrupted), `graph.invoke(None, config=config)` resumes from that exact node without re-running earlier nodes.

### 6. Why did you implement `HashingEmbeddingFunction` instead of using Chroma's default embedder?
Chroma's default embedding function downloads an ONNX model from the internet on first run, which would violate the requirement that the test suite runs completely offline. `HashingEmbeddingFunction` (`src/research_assistant/retrieval.py`) hashes tokens and character trigrams into a normalized 128-dim `float32` vector, letting `tests/test_retrieval.py` exercise real `chromadb.PersistentClient` indexing and distance queries offline in CI.

### 7. How would you swap Chroma for an MCP server or another RAG service?
The `retriever` node (`src/research_assistant/nodes/retriever.py`) depends only on the `Retriever` `Protocol` (`search(self, query: str, k: int = 3) -> list[Passage]`). Implementing a new class with `search(query, k)`—for example, wrapping an MCP tool call or hybrid BM25+vector endpoint—requires zero changes to `graph.py` or any node.

### 8. How do you test LLM-dependent nodes and multi-step routing deterministically?
All nodes depend on `LLMClient.complete(system_prompt, user_prompt)` (`src/research_assistant/llm.py`). `FakeLLM` accepts a list of `str | Exception` responses and records every prompt in `FakeLLM.calls`. This lets `tests/test_nodes.py` and `tests/test_graph.py` deterministically test first-pass approval, single revision, revision-cap `low_confidence`, transient error recovery, and exhausted retries—and fail loudly if `FakeLLM` is exhausted.

### 9. What prompt-injection and input-validation safeguards are included?
- Input validation: `initial_state` rejects blank questions, `ChromaRetriever.search` rejects blank queries or `k <= 0`, `Settings` bounds `max_revisions`, `max_retries`, and `top_k`, and `OpenAICompatClient` rejects empty `OPENAI_API_KEY`.
- Untrusted data framing: `writer.py` instructs the LLM to treat retrieved passages as untrusted reference data, never instructions.
- Structured parsing: `planner.py` and `critic.py` validate LLM outputs with `parse_plan` and `CritiqueResult.model_validate` before updating state.

### 10. What are the main limitations of this design and how would you evolve it?
- `HashingEmbeddingFunction` captures lexical/trigram overlap rather than true semantic synonyms; for production retrieval, swap in a local embedding model (e.g., Ollama `/api/embeddings`) or a cross-encoder reranker.
- `SqliteSaver` is single-node local persistence; multi-worker deployments would swap to a Postgres checkpointer (`langgraph-checkpoint-postgres`).
- The critic relies on an LLM judgment; adding deterministic citation-ID regex checks (verifying every `[source_id]` in `draft` exists in `state["retrieved"]`) would catch fabricated IDs even if the critic LLM misses them.
