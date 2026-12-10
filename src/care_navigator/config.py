"""Configuration, read once from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    db_path: Path = Path(os.getenv("DB_PATH", "data/providers.db"))
    taxonomy_csv: str | None = os.getenv("NUCC_TAXONOMY_CSV")
    embedding_cache: Path = Path(os.getenv("EMBEDDING_CACHE", "data/embeddings"))
    strict_grounding: bool = os.getenv("STRICT_GROUNDING", "").lower() in {"1", "true", "yes"}
    enable_llm_guardrail: bool = os.getenv("ENABLE_LLM_GUARDRAIL", "").lower() in {"1", "true", "yes"}
    max_query_chars: int = int(os.getenv("MAX_QUERY_CHARS", "2000"))
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))

    @property
    def llm_configured(self) -> bool:
        return bool(os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"))


settings = Settings()
