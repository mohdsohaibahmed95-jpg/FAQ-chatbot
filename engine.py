"""Core FAQ matching engine combining TF-IDF cosine similarity and intent/keyword scoring."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time

from .config import Settings
from .exceptions import DuplicateFAQError, InvalidQueryError, KnowledgeBaseError
from .models import (
    CategorySummary,
    ChatRequest,
    ChatResponse,
    FAQCreateRequest,
    FAQItem,
    RelatedFAQ,
)
from .nlp import TextPreprocessor, TfidfCosineIndex

logger = logging.getLogger("task2.faq_chatbot.engine")


class FAQChatbotEngine:
    """Thread-safe NLP FAQ matching engine with live re-indexing support."""

    def __init__(self, settings: Settings, faqs: list[FAQItem] | None = None) -> None:
        self._settings = settings
        self._preprocessor = TextPreprocessor(prefer_nltk=settings.prefer_nltk)
        self._index = TfidfCosineIndex()
        self._lock = threading.RLock()
        self._faqs: list[FAQItem] = []
        self._faq_keyword_sets: list[set[str]] = []

        if faqs is not None:
            self._faqs = list(faqs)
        else:
            self._faqs = self._load_faqs_from_disk(Path(settings.faq_data_path))

        self._rebuild_index()

    @property
    def nlp_backend(self) -> str:
        return self._preprocessor.backend_name

    @property
    def faq_count(self) -> int:
        with self._lock:
            return len(self._faqs)

    @property
    def vocabulary_size(self) -> int:
        with self._lock:
            return self._index.vocabulary_size

    def _load_faqs_from_disk(self, path: Path) -> list[FAQItem]:
        if not path.exists():
            raise KnowledgeBaseError(f"FAQ dataset file not found: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, list) or not raw:
                raise KnowledgeBaseError("FAQ dataset must be a non-empty JSON array.")
            return [FAQItem.model_validate(item) for item in raw]
        except KnowledgeBaseError:
            raise
        except Exception as exc:
            raise KnowledgeBaseError(f"Failed to parse FAQ dataset: {exc}") from exc

    def _build_document_features(self, faq: FAQItem) -> list[str]:
        """Combine question, keywords, and intent text into weighted NLP features."""
        question_feats = self._preprocessor.extract_features(faq.question, include_bigrams=True)
        keyword_text = " ".join(faq.keywords)
        keyword_feats = self._preprocessor.extract_features(keyword_text, include_bigrams=False)
        intent_feats = self._preprocessor.tokenize(faq.intent.replace("_", " "))
        # Repeat question features slightly so question phrasing dominates over tags.
        return question_feats + question_feats + keyword_feats + intent_feats

    def _rebuild_index(self) -> None:
        with self._lock:
            tokenized_docs = [self._build_document_features(faq) for faq in self._faqs]
            self._faq_keyword_sets = [
                set(self._preprocessor.tokenize(faq.question + " " + " ".join(faq.keywords)))
                for faq in self._faqs
            ]
            self._index.fit(tokenized_docs)
            logger.info(
                "Indexed %d FAQs (vocabulary=%d, backend=%s)",
                len(self._faqs),
                self._index.vocabulary_size,
                self.nlp_backend,
            )

    def list_faqs(self, category: str | None = None) -> list[FAQItem]:
        """Return all FAQs, optionally filtered by case-insensitive category."""
        with self._lock:
            if not category:
                return list(self._faqs)
            target = category.strip().lower()
            return [faq for faq in self._faqs if faq.category.lower() == target]

    def list_categories(self) -> list[CategorySummary]:
        """Return category names with item counts."""
        with self._lock:
            counts = Counter(faq.category for faq in self._faqs)
            return [
                CategorySummary(name=name, count=count)
                for name, count in sorted(counts.items(), key=lambda pair: pair[0])
            ]

    def add_faq(self, payload: FAQCreateRequest) -> FAQItem:
        """Add a new FAQ at runtime and immediately rebuild the TF-IDF index."""
        with self._lock:
            norm_new = payload.question.strip().lower()
            for existing in self._faqs:
                if existing.question.strip().lower() == norm_new:
                    raise DuplicateFAQError(payload.question)

            next_id = f"faq-{len(self._faqs) + 1:03d}"
            item = FAQItem(
                id=next_id,
                question=payload.question,
                answer=payload.answer,
                category=payload.category,
                intent=payload.intent,
                keywords=payload.keywords,
            )
            self._faqs.append(item)
            self._rebuild_index()
            return item

    def answer_query(self, request: ChatRequest) -> ChatResponse:
        """Preprocess query, compute cosine + intent similarity, and return best match."""
        if len(request.message) > self._settings.max_query_length:
            raise InvalidQueryError(
                f"Query exceeds maximum length of {self._settings.max_query_length} characters.",
                details={"max_length": self._settings.max_query_length, "actual": len(request.message)},
            )

        start = time.perf_counter()
        query_unigrams = self._preprocessor.tokenize(request.message)
        query_features = self._preprocessor.extract_features(request.message, include_bigrams=True)
        query_token_set = set(query_unigrams)

        with self._lock:
            cosine_scores = self._index.query_similarities(query_features)
            scored_indices: list[tuple[int, float]] = []
            category_filter = request.category_filter.strip().lower() if request.category_filter else None

            for idx, faq in enumerate(self._faqs):
                if category_filter and faq.category.lower() != category_filter:
                    continue
                cos = float(cosine_scores[idx])
                kw_set = self._faq_keyword_sets[idx]
                if query_token_set and kw_set:
                    overlap = len(query_token_set & kw_set) / len(query_token_set | kw_set)
                else:
                    overlap = 0.0
                combined = min(1.0, (0.82 * cos) + (0.18 * overlap))
                scored_indices.append((idx, round(combined, 4)))

            scored_indices.sort(key=lambda pair: pair[1], reverse=True)
            top_candidates = scored_indices[: request.top_k]

            suggestions = [
                RelatedFAQ(
                    id=self._faqs[idx].id,
                    question=self._faqs[idx].question,
                    category=self._faqs[idx].category,
                    intent=self._faqs[idx].intent,
                    score=score,
                )
                for idx, score in top_candidates
            ]

            best_idx, best_score = scored_indices[0] if scored_indices else (-1, 0.0)
            matched = best_idx >= 0 and best_score >= self._settings.confidence_threshold

            if matched:
                best_faq = self._faqs[best_idx]
                answer = best_faq.answer
                matched_id = best_faq.id
                matched_q = best_faq.question
                matched_cat = best_faq.category
                matched_intent = best_faq.intent
            else:
                answer = (
                    "I couldn't find a high-confidence FAQ match for your question. "
                    "Please try rephrasing or pick one of the related questions below."
                )
                matched_id = None
                matched_q = None
                matched_cat = None
                matched_intent = None

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.info(
            "FAQ query matched=%s score=%.4f intent=%s latency=%.2fms",
            matched,
            best_score,
            matched_intent or "none",
            latency_ms,
        )

        return ChatResponse(
            query=request.message,
            matched=matched,
            answer=answer,
            confidence=best_score,
            matched_faq_id=matched_id,
            matched_question=matched_q,
            category=matched_cat,
            intent=matched_intent,
            preprocessed_tokens=query_unigrams,
            nlp_backend=self.nlp_backend,
            suggestions=suggestions,
            latency_ms=latency_ms,
            timestamp=datetime.now(timezone.utc),
        )
