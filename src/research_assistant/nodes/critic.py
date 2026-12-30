"""Critic node: verifies that every claim in the draft is supported by passages."""

from __future__ import annotations

import json
import re
from typing import Any

from research_assistant.llm import LLMClient
from research_assistant.state import (
    AgentState,
    CritiqueResult,
    NodeFn,
    Passage,
    append_trace,
)

_CRITIC_SYSTEM_PROMPT = (
    "You are a strict fact-checking critic. Check whether every claim in the draft "
    "is supported by the retrieved passages and properly cites source_ids. "
    'Return ONLY JSON: {"decision": "approve" | "revise", "reasons": ["..."]}.'
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_critique(raw: str) -> CritiqueResult:
    """Parse and validate the critic's JSON verdict."""
    cleaned = _FENCE_RE.sub("", raw.strip()).strip()
    if not cleaned:
        raise ValueError("critic returned an empty response")
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError("critic output must be a JSON object")
    return CritiqueResult.model_validate(payload)


def _format_passages(passages: list[Passage]) -> str:
    if not passages:
        return "(no passages retrieved)"
    return "\n\n".join(f"[{p.source_id}]\n{p.text}" for p in passages)


def make_critic_node(llm: LLMClient) -> NodeFn:
    """Create the critic node bound to an LLMClient."""

    def critic_node(state: AgentState) -> dict[str, Any]:
        user_prompt = (
            f"Question: {state['question']}\n\n"
            f"Retrieved passages:\n{_format_passages(state.get('retrieved', []))}\n\n"
            f"Draft answer:\n{state.get('draft', '')}"
        )
        raw = llm.complete(system_prompt=_CRITIC_SYSTEM_PROMPT, user_prompt=user_prompt)
        critique = parse_critique(raw)
        return {
            "critique": critique,
            "error": None,
            "failed_node": None,
            "trace": append_trace(
                state,
                node="critic",
                status="ok",
                detail=f"decision={critique.decision}",
            ),
        }

    return critic_node
