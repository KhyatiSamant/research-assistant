"""Planner node: decomposes a research question into focused sub-questions."""

from __future__ import annotations

import json
import re
from typing import Any

from research_assistant.llm import LLMClient
from research_assistant.state import AgentState, NodeFn, append_trace

_PLANNER_SYSTEM_PROMPT = (
    "You are a research planner. Break the user's question into 1 to 4 concise, "
    "non-overlapping search sub-questions. Return ONLY a JSON array of strings."
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_plan(raw: str) -> list[str]:
    """Parse a JSON list of sub-questions, falling back to bullet/line parsing."""
    cleaned = _FENCE_RE.sub("", raw.strip()).strip()
    if not cleaned:
        raise ValueError("planner returned an empty response")

    items: list[str] = []
    if cleaned.startswith("["):
        parsed = json.loads(cleaned)
        if not isinstance(parsed, list):
            raise ValueError("planner JSON output must be a list")
        items = [str(item).strip() for item in parsed if str(item).strip()]
    else:
        for line in cleaned.splitlines():
            stripped = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", line.strip())
            if stripped:
                items.append(stripped)

    if not items:
        raise ValueError("planner produced zero sub-questions")
    return items[:4]


def make_planner_node(llm: LLMClient) -> NodeFn:
    """Create the planner node bound to an LLMClient."""

    def planner_node(state: AgentState) -> dict[str, Any]:
        raw = llm.complete(
            system_prompt=_PLANNER_SYSTEM_PROMPT,
            user_prompt=f"Question: {state['question']}",
        )
        plan = parse_plan(raw)
        return {
            "plan": plan,
            "error": None,
            "failed_node": None,
            "trace": append_trace(
                state,
                node="planner",
                status="ok",
                detail=f"{len(plan)} sub-question(s)",
            ),
        }

    return planner_node
