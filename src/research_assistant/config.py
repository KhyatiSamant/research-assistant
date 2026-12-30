"""Validated runtime configuration loaded from environment variables.

Keeping configuration in a single immutable object avoids scattered os.getenv
calls and ensures invalid bounds (e.g. negative retries) fail at startup.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ProviderName = Literal["fake", "ollama", "openai"]


def _non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned


class Settings(BaseModel):
    """Application settings with safe defaults for local offline runs."""

    model_config = ConfigDict(frozen=True)

    provider: ProviderName = "fake"
    db_path: str = "research_state.sqlite"
    chroma_dir: str = ".chroma"
    corpus_dir: str = "data/corpus"
    max_revisions: int = Field(default=2, ge=0, le=10)
    max_retries: int = Field(default=2, ge=0, le=10)
    top_k: int = Field(default=3, ge=1, le=20)

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    @field_validator("db_path", "chroma_dir", "corpus_dir", "ollama_base_url", "ollama_model")
    @classmethod
    def _validate_non_empty(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "setting")
        return _non_empty(value, str(field_name))


def load_settings() -> Settings:
    """Load and validate Settings from process environment variables."""
    provider_raw = os.getenv("RESEARCH_PROVIDER", "fake").strip().lower()
    if provider_raw not in ("fake", "ollama", "openai"):
        raise ValueError(
            f"Unsupported RESEARCH_PROVIDER={provider_raw!r}; expected fake, ollama, or openai"
        )
    provider: ProviderName = provider_raw  # type: ignore[assignment]

    return Settings(
        provider=provider,
        db_path=os.getenv("RESEARCH_DB_PATH", "research_state.sqlite"),
        chroma_dir=os.getenv("RESEARCH_CHROMA_DIR", ".chroma"),
        corpus_dir=os.getenv("RESEARCH_CORPUS_DIR", "data/corpus"),
        max_revisions=int(os.getenv("RESEARCH_MAX_REVISIONS", "2")),
        max_retries=int(os.getenv("RESEARCH_MAX_RETRIES", "2")),
        top_k=int(os.getenv("RESEARCH_TOP_K", "3")),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )
