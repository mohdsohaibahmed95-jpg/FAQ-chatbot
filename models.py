"""Pydantic models for Task 2 FAQ Chatbot API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field, field_validator


class FAQItem(BaseModel):
    """Single FAQ record in the knowledge base."""

    id: str
    question: str
    answer: str
    category: str
    intent: str
    keywords: list[str] = Field(default_factory=list)


class FAQCreateRequest(BaseModel):
    """Payload for dynamically adding a new FAQ entry."""

    question: str = Field(..., min_length=5, max_length=300)
    answer: str = Field(..., min_length=5, max_length=2000)
    category: str = Field(default="General", min_length=2, max_length=60)
    intent: str = Field(default="custom_faq", min_length=2, max_length=60)
    keywords: list[str] = Field(default_factory=list)

    @field_validator("question", "answer", "category", "intent")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class ChatRequest(BaseModel):
    """Incoming user message for FAQ matching."""

    message: str = Field(..., min_length=1, max_length=1000, description="User's question.")
    top_k: int = Field(default=3, ge=1, le=5, description="Number of related suggestions to return.")
    category_filter: str | None = Field(
        default=None,
        description="Optional category name to restrict FAQ matching.",
    )

    @field_validator("message")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message must not be empty or whitespace only.")
        return cleaned


class RelatedFAQ(BaseModel):
    """Candidate FAQ returned alongside the top chatbot answer."""

    id: str
    question: str
    category: str
    intent: str
    score: float


class ChatResponse(BaseModel):
    """Structured chatbot reply with similarity score and NLP diagnostics."""

    query: str
    matched: bool
    answer: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    matched_faq_id: str | None = None
    matched_question: str | None = None
    category: str | None = None
    intent: str | None = None
    preprocessed_tokens: list[str]
    nlp_backend: str
    suggestions: list[RelatedFAQ]
    latency_ms: float
    timestamp: datetime


class FAQListResponse(BaseModel):
    """Collection of FAQ records."""

    items: list[FAQItem]
    total: int


class CategorySummary(BaseModel):
    """Category name with count of FAQs."""

    name: str
    count: int


class CategoriesResponse(BaseModel):
    """List of available FAQ categories."""

    categories: list[CategorySummary]


class HealthResponse(BaseModel):
    """Health and index metadata for the FAQ Chatbot service."""

    status: Literal["ok"]
    service: str
    version: str
    faq_count: int
    vocabulary_size: int
    nlp_backend: str
    confidence_threshold: float


class ErrorResponse(BaseModel):
    """Consistent error envelope for all API error responses."""

    error_code: str
    message: str
    details: dict = Field(default_factory=dict)
