# Task 2 — Chatbot for FAQs

An NLP-powered FAQ Chatbot built with **FastAPI**, **NumPy/SciPy TF-IDF + Cosine Similarity**, and an interactive **HTML/CSS/JS** Chat UI. Automatically leverages **NLTK** when installed, with a built-in deterministic NLP preprocessing fallback so it runs reliably out of the box in offline or zero-corpus environments.

## Features
- **Curated 28-FAQ Knowledge Base**: Covers Internship Program, Project Submission, Account & Security, API & Platform, and Support & Billing (`src/data/faqs.json`).
- **NLP Preprocessing Pipeline**: Lowercasing, contraction expansion, punctuation cleaning, tokenization, stopword removal, stemming, and unigram/bigram extraction.
- **Hybrid Matching Engine**: Sublinear TF-IDF cosine similarity (82% weight) combined with keyword/intent Jaccard overlap (18% weight) and configurable confidence threshold.
- **Live FAQ Ingestion**: Add new FAQs via the UI or `POST /api/faqs` with automatic TF-IDF index rebuilding.
- **Interactive Chat UI**: Confidence score badges, category scoping, NLP token diagnostics, clickable related FAQ suggestions, and a live FAQ explorer.

## Run Independently

```bash
cd task-2
pip install -r requirements.txt
uvicorn src.app:app --host 0.0.0.0 --port 8002 --reload
```

Open `http://localhost:8002` in your browser (or `http://localhost:8002/docs` for Swagger UI).

## API Endpoints
- `GET /api/health` — Service health, FAQ count, vocabulary size, and active NLP backend.
- `POST /api/chat` — Ask a question (`message`, optional `top_k`, optional `category_filter`).
- `GET /api/faqs` — List all FAQs (optional `?category=...`).
- `POST /api/faqs` — Add a new FAQ and live-rebuild the TF-IDF index.
- `GET /api/categories` — List FAQ categories with counts.

### Example `curl` Request
```bash
curl -X POST http://localhost:8002/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "How many tasks do I need for the certificate?", "top_k": 3}'
```

## Run Tests

```bash
cd task-2
python3 -m unittest discover -s tests -v
```
