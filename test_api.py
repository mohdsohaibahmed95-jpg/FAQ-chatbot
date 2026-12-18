"""API integration tests for Task 2 FastAPI FAQ Chatbot."""

from __future__ import annotations

import unittest
from fastapi.testclient import TestClient

from src.app import create_app
from src.config import Settings


class TestFAQChatbotAPI(unittest.TestCase):
    def setUp(self) -> None:
        settings = Settings(confidence_threshold=0.18, prefer_nltk=False)
        self.client = TestClient(create_app(settings=settings))

    def test_ui_serves_html(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("FAQ Chatbot", res.text)

    def test_health_endpoint(self) -> None:
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        self.assertGreaterEqual(data["faq_count"], 25)
        self.assertGreater(data["vocabulary_size"], 50)

    def test_chat_endpoint_matches_question(self) -> None:
        res = self.client.post(
            "/api/chat",
            json={"message": "How do I submit my completed tasks?", "top_k": 3},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["matched"])
        self.assertEqual(body["intent"], "submission_process")
        self.assertLessEqual(len(body["suggestions"]), 3)

    def test_blank_message_returns_422(self) -> None:
        res = self.client.post("/api/chat", json={"message": "   "})
        self.assertEqual(res.status_code, 422)
        self.assertEqual(res.json()["error_code"], "VALIDATION_ERROR")

    def test_list_faqs_and_categories(self) -> None:
        cat_res = self.client.get("/api/categories")
        self.assertEqual(cat_res.status_code, 200)
        categories = [c["name"] for c in cat_res.json()["categories"]]
        self.assertIn("Internship Program", categories)

        faq_res = self.client.get("/api/faqs", params={"category": "Internship Program"})
        self.assertEqual(faq_res.status_code, 200)
        self.assertGreater(faq_res.json()["total"], 0)

    def test_create_faq_and_duplicate_conflict(self) -> None:
        payload = {
            "question": "Is there a student discount for Pro plans?",
            "answer": "Verified students receive 50% off Pro subscriptions.",
            "category": "Support & Billing",
            "intent": "student_discount",
            "keywords": ["student", "discount", "edu"],
        }
        create_res = self.client.post("/api/faqs", json=payload)
        self.assertEqual(create_res.status_code, 201)

        dup_res = self.client.post("/api/faqs", json=payload)
        self.assertEqual(dup_res.status_code, 409)
        self.assertEqual(dup_res.json()["error_code"], "DUPLICATE_FAQ")


if __name__ == "__main__":
    unittest.main()
