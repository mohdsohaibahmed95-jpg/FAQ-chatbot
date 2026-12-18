"""Custom exception hierarchy for Task 2 FAQ Chatbot."""

from __future__ import annotations


class ChatbotError(Exception):
    """Base exception for FAQ Chatbot domain errors."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "CHATBOT_ERROR",
        status_code: int = 500,
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        self.details = details or {}


class KnowledgeBaseError(ChatbotError):
    """Raised when the FAQ dataset cannot be loaded or validated."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            error_code="KNOWLEDGE_BASE_ERROR",
            status_code=500,
            details=details or {},
        )


class InvalidQueryError(ChatbotError):
    """Raised when a user query fails domain validation."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message,
            error_code="INVALID_QUERY",
            status_code=400,
            details=details or {},
        )


class DuplicateFAQError(ChatbotError):
    """Raised when attempting to add an FAQ with an already existing question."""

    def __init__(self, question: str) -> None:
        super().__init__(
            f"An FAQ with a matching question already exists: '{question}'.",
            error_code="DUPLICATE_FAQ",
            status_code=409,
            details={"question": question},
        )
