# Hallucination Mitigation in Agents

LLMs can invent plausible-sounding citations or facts when retrieved context is sparse.
Three practical defenses are:
1. Grounding prompts: instruct the writer to cite explicit source IDs for every claim.
2. Evidence verification: run a separate critic step that checks claims against passages.
3. Abstention: allow the agent to flag low confidence instead of guessing when evidence is missing.
