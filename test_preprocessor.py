"""Unit tests for NLP TextPreprocessor and TfidfCosineIndex."""

from __future__ import annotations

import unittest
from src.nlp.preprocessor import TextPreprocessor
from src.nlp.vectorizer import TfidfCosineIndex


class TestTextPreprocessor(unittest.TestCase):
    def setUp(self) -> None:
        self.prep = TextPreprocessor(prefer_nltk=False)

    def test_contraction_expansion_and_stopword_removal(self) -> None:
        tokens = self.prep.tokenize("I can't reset my password!")
        self.assertIn("cannot", tokens)
        self.assertIn("reset", tokens)
        self.assertIn("password", tokens)
        self.assertNotIn("my", tokens)

    def test_stemming_normalizes_inflections(self) -> None:
        t1 = self.prep.tokenize("submitting tasks")
        t2 = self.prep.tokenize("submit task")
        self.assertEqual(t1, t2)

    def test_bigram_feature_extraction(self) -> None:
        feats = self.prep.extract_features("github repository naming", include_bigrams=True)
        self.assertTrue(any("_" in f for f in feats))


class TestTfidfCosineIndex(unittest.TestCase):
    def test_cosine_similarity_ranking(self) -> None:
        index = TfidfCosineIndex()
        docs = [
            ["reset", "password", "login"],
            ["github", "repo", "naming", "codealpha"],
            ["refund", "policy", "billing", "cancel"],
        ]
        index.fit(docs)
        scores = index.query_similarities(["reset", "password"])
        self.assertEqual(int(scores.argmax()), 0)
        self.assertGreater(float(scores[0]), float(scores[1]))
        self.assertGreater(float(scores[0]), float(scores[2]))

    def test_empty_query_returns_zeros(self) -> None:
        index = TfidfCosineIndex()
        index.fit([["alpha", "beta"]])
        scores = index.query_similarities([])
        self.assertEqual(float(scores[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
