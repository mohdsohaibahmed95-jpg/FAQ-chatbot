"""Environment-driven configuration for Task 2: Chatbot for FAQs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DEFAULT_FAQ_DATA_PATH = str(Path(__file__).resolve().parent / "data" / "faqs.json")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration for the FAQ Chatbot service."""

    app_name: str = "CodeAlpha FAQ Chatbot"
    app_version: str = "1.0.0"
    host: str = os.getenv("TASK2_HOST", "0.0.0.0")
    port: int = int(os.getenv("TASK2_PORT", "8002"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()

    faq_data_path: str = os.getenv("FAQ_DATA_PATH", DEFAULT_FAQ_DATA_PATH)
    confidence_threshold: float = float(os.getenv("FAQ_CONFIDENCE_THRESHOLD", "0.18"))
    default_top_k: int = int(os.getenv("FAQ_TOP_K", "3"))
    max_query_length: int = int(os.getenv("FAQ_MAX_QUERY_CHARS", "1000"))
    prefer_nltk: bool = os.getenv("FAQ_PREFER_NLTK", "true").strip().lower() in {"1", "true", "yes"}


def get_settings() -> Settings:
    """Return a fresh Settings snapshot from current environment variables."""
    return Settings(
        host=os.getenv("TASK2_HOST", "0.0.0.0"),
        port=int(os.getenv("TASK2_PORT", "8002")),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        faq_data_path=os.getenv("FAQ_DATA_PATH", DEFAULT_FAQ_DATA_PATH),
        confidence_threshold=float(os.getenv("FAQ_CONFIDENCE_THRESHOLD", "0.18")),
        default_top_k=int(os.getenv("FAQ_TOP_K", "3")),
        max_query_length=int(os.getenv("FAQ_MAX_QUERY_CHARS", "1000")),
        prefer_nltk=os.getenv("FAQ_PREFER_NLTK", "true").strip().lower() in {"1", "true", "yes"},
    )
