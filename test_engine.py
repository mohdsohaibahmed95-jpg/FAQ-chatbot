"""Unit tests for FAQChatbotEngine matching, filtering, and live re-indexing."""

from __future__ import annotations

import unittest
from src.config import Settings
from src.engine import FAQChatbotEngine
from src.exceptions import DuplicateFAQError, InvalidQueryError, KnowledgeBaseError
from src.models import ChatRequest, FAQCreateRequest


class TestFAQChatbotEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(confidence_threshold=0.18, prefer_nltk=False)
        self.engine = FAQChatbotEngine(self.settings)

    def test_paraphrased_queries_match_expected_intents(self) -> None:
        cases = [
            ("How many tasks are needed to get my certificate?", "certificate_eligibility"),
            ("What format should I use for my GitHub repo name?", "github_naming"),
            ("How can I turn on 2FA authenticator security?", "enable_2fa"),
            ("What is your money back refund guarantee?", "refund_policy"),
            ("Can I run this project in Docker compose?", "docker_execution"),
        ]
        for query, expected_intent in cases:
            res = self.engine.answer_query(ChatRequest(message=query))
            self.assertTrue(res.matched, f"Expected match for: {query}")
            self.assertEqual(res.intent, expected_intent, f"Wrong intent for: {query}")
            self.assertGreaterEqual(res.confidence, self.settings.confidence_threshold)

    def test_unrelated_query_returns_graceful_fallback(self) -> None:
        res = self.engine.answer_query(ChatRequest(message="quantum pineapple submarine recipe"))
        self.assertFalse(res.matched)
        self.assertIsNone(res.matched_faq_id)
        self.assertIn("couldn't find a high-confidence FAQ match", res.answer)

    def test_category_filter_scopes_results(self) -> None:
        res = self.engine.answer_query(
            ChatRequest(message="reset password", category_filter="Account & Security")
        )
        self.assertTrue(res.matched)
        self.assertEqual(res.category, "Account & Security")

    def test_live_add_faq_and_duplicate_rejection(self) -> None:
        initial_count = self.engine.faq_count
        created = self.engine.add_faq(
            FAQCreateRequest(
                question="Does the platform support dark mode themes?",
                answer="Dark mode can be enabled from Display Preferences.",
                category="UI & Settings",
                intent="dark_mode",
                keywords=["dark mode", "theme", "appearance"],
            )
        )
        self.assertEqual(self.engine.faq_count, initial_count + 1)

        res = self.engine.answer_query(ChatRequest(message="How do I enable dark mode theme?"))
        self.assertTrue(res.matched)
        self.assertEqual(res.matched_faq_id, created.id)

        with self.assertRaises(DuplicateFAQError):
            self.engine.add_faq(
                FAQCreateRequest(
                    question="Does the platform support dark mode themes?",
                    answer="Duplicate answer text.",
                )
            )

    def test_missing_faq_file_raises_knowledge_base_error(self) -> None:
        with self.assertRaises(KnowledgeBaseError):
            FAQChatbotEngine(Settings(faq_data_path="/nonexistent/faqs.json"))

    def test_max_query_length_enforced(self) -> None:
        engine = FAQChatbotEngine(Settings(max_query_length=12, prefer_nltk=False))
        with self.assertRaises(InvalidQueryError):
            engine.answer_query(ChatRequest(message="This query is longer than twelve characters"))


if __name__ == "__main__":
    unittest.main()
