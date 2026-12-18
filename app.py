"""FastAPI application entry point for Task 2: Chatbot for FAQs."""

from __future__ import annotations

from pathlib import Path
from fastapi import FastAPI, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .engine import FAQChatbotEngine
from .exceptions import ChatbotError
from .logging_config import configure_logging
from .models import (
    CategoriesResponse,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    FAQCreateRequest,
    FAQItem,
    FAQListResponse,
    HealthResponse,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    settings: Settings | None = None,
    engine: FAQChatbotEngine | None = None,
) -> FastAPI:
    """Create and configure the FastAPI FAQ Chatbot application."""
    active_settings = settings or get_settings()
    logger = configure_logging(active_settings.log_level)
    chatbot_engine = engine or FAQChatbotEngine(active_settings)

    app = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        description=(
            "NLP-powered FAQ Chatbot using text preprocessing, TF-IDF vectorization, "
            "cosine similarity, and intent/keyword matching."
        ),
    )

    app.state.settings = active_settings
    app.state.engine = chatbot_engine

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.exception_handler(ChatbotError)
    async def handle_chatbot_error(_request: Request, exc: ChatbotError) -> JSONResponse:
        logger.warning("Chatbot domain error [%s]: %s", exc.error_code, exc.message)
        payload = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=jsonable_encoder(payload))

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", [])),
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "validation_error")),
            }
            for err in exc.errors()
        ]
        payload = ErrorResponse(
            error_code="VALIDATION_ERROR",
            message="Request payload failed validation.",
            details={"errors": sanitized_errors},
        )
        return JSONResponse(status_code=422, content=jsonable_encoder(payload))

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        payload = ErrorResponse(
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
            details={},
        )
        return JSONResponse(status_code=500, content=jsonable_encoder(payload))

    @app.get("/", include_in_schema=False)
    async def serve_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health", response_model=HealthResponse, tags=["System"])
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service=active_settings.app_name,
            version=active_settings.app_version,
            faq_count=chatbot_engine.faq_count,
            vocabulary_size=chatbot_engine.vocabulary_size,
            nlp_backend=chatbot_engine.nlp_backend,
            confidence_threshold=active_settings.confidence_threshold,
        )

    @app.post(
        "/api/chat",
        response_model=ChatResponse,
        responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
        tags=["Chatbot"],
    )
    async def chat(payload: ChatRequest) -> ChatResponse:
        return chatbot_engine.answer_query(payload)

    @app.get("/api/faqs", response_model=FAQListResponse, tags=["Knowledge Base"])
    async def list_faqs(
        category: str | None = Query(default=None, description="Optional category filter"),
    ) -> FAQListResponse:
        items = chatbot_engine.list_faqs(category=category)
        return FAQListResponse(items=items, total=len(items))

    @app.post(
        "/api/faqs",
        response_model=FAQItem,
        status_code=201,
        responses={409: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
        tags=["Knowledge Base"],
    )
    async def create_faq(payload: FAQCreateRequest) -> FAQItem:
        return chatbot_engine.add_faq(payload)

    @app.get("/api/categories", response_model=CategoriesResponse, tags=["Knowledge Base"])
    async def list_categories() -> CategoriesResponse:
        return CategoriesResponse(categories=chatbot_engine.list_categories())

    return app


app = create_app()
