"""LLM client abstraction with offline FakeLLM, OllamaClient, and OpenAICompatClient.

Keeping the interface to a single `complete(system_prompt, user_prompt)` method
makes every node trivial to unit-test with FakeLLM and easy to swap backends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from research_assistant.config import Settings


class LLMClient(Protocol):
    """Minimal synchronous LLM interface used by all graph nodes."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's text completion for the given prompts."""
        ...


@dataclass(frozen=True, slots=True)
class RecordedPrompt:
    """Captures exact prompts passed to FakeLLM for unit test assertions."""

    system_prompt: str
    user_prompt: str


@dataclass
class FakeLLM:
    """Deterministic scripted LLM for offline tests.

    Accepts strings or Exceptions in `responses` so tests can simulate both
    normal completions and transient node failures for retry verification.
    """

    responses: list[str | Exception]
    calls: list[RecordedPrompt] = field(default_factory=list, init=False)
    _cursor: int = field(default=0, init=False, repr=False)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append(RecordedPrompt(system_prompt=system_prompt, user_prompt=user_prompt))
        if self._cursor >= len(self.responses):
            raise RuntimeError(f"FakeLLM exhausted after {len(self.responses)} response(s)")
        item = self.responses[self._cursor]
        self._cursor += 1
        if isinstance(item, Exception):
            raise item
        return item


@dataclass(frozen=True, slots=True)
class OllamaClient:
    """Local Ollama REST client (no API key required)."""

    base_url: str
    model: str
    timeout_seconds: float = 60.0

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url.rstrip('/')}/api/chat"
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
        message = data.get("message", {})
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Ollama response missing message.content")
        return content


@dataclass(frozen=True, slots=True)
class OpenAICompatClient:
    """Client for OpenAI or any OpenAI-compatible `/chat/completions` endpoint."""

    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 60.0

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ValueError("OPENAI_API_KEY must be set when using OpenAICompatClient")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
        choices = data.get("choices", [])
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError("OpenAI-compatible response missing choices[0]")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str):
            raise RuntimeError("OpenAI-compatible response missing message.content")
        return content


def build_llm_client(settings: Settings) -> LLMClient:
    """Construct the configured LLM client from validated Settings."""
    if settings.provider == "ollama":
        return OllamaClient(base_url=settings.ollama_base_url, model=settings.ollama_model)
    if settings.provider == "openai":
        return OpenAICompatClient(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_model,
        )
    raise ValueError(
        "FakeLLM requires scripted responses; pass FakeLLM(...) directly in tests or select "
        "RESEARCH_PROVIDER=ollama|openai for live runs."
    )
