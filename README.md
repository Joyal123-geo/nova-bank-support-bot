# Nova Bank RAG Customer Support Bot

End-to-end Retrieval-Augmented Generation (RAG) customer support assistant for **Nova Bank** (a fictional bank knowledge base of 34 markdown articles across 8 categories).

> **Note**: Nova Bank is entirely fictional; all fees, limits, and interest rates are synthetic data created for this project.

## Architecture

```mermaid
flowchart LR
    U[Customer Query] --> PII[PII Masking & Secret Guardrail]
    PII --> R[Intent Router]
    R -->|faq / fraud / complaint| RET[Hybrid Retrieval: Chroma + BM25 + RRF]
    R -->|account_specific| LIVE[Live-Data Guardrail + Support Ticket]
    RET --> RR[Cross-Encoder Reranker]
    RR --> GATE{Confidence >= Threshold?}
    GATE -->|No| IDK["I Don't Know" Abstention + Helpline]
    GATE -->|Yes| LLM[Grounded Generator: OpenAI / Anthropic / Gemini / Ollama / Extractive Fallback]
    LLM --> POST[Citations + Rate-Sheet Note + Fraud/Ticket Escalation]
```

## Implemented Steps

1. **Knowledge Base (`data/*.md`)**: 34 articles across `accounts`, `cards`, `payments`, `loans`, `digital`, `fees`, `security`, and `grievance`, including `fee-002` (`status: archived`) to verify outdated policy filtering.
2. **Ingestion (`ingest.py`)**: YAML front-matter parsing, paragraph/table-aware chunking, `BAAI/bge-small-en-v1.5` embeddings stored in Chroma (`chroma_db/`), and `chunks.jsonl` export.
3. **Grounded RAG Pipeline (`pipeline.py`, `llm.py`)**: Grounded prompting, `[doc_id]` citations, loan rate-sheet disclaimer, confidence gating (`MIN_VECTOR_SIMILARITY`, `MIN_RERANK_PROB`) for `"I don't know"` abstention, and multi-provider support (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `Ollama`, plus offline extractive fallback).
4. **PII Masking, Routing & Tickets (`pii.py`, `router.py`, `tickets.py`)**: Redacts card numbers, Aadhaar, PAN, account numbers, emails, phone numbers, and OTP/PIN/CVV/passwords (while preserving Nova Bank helpline `1800-123-4567`). Routes `fraud_security`, `complaint_escalation`, `account_specific`, and `faq`, and persists mock tickets in `tickets.json`.
5. **Hybrid Search, Reranking & Evaluation (`retriever.py`, `eval.py`, `eval_questions.json`)**: Combines Chroma cosine search + `BM25Okapi` via Reciprocal Rank Fusion (`RRF`), reranks with `cross-encoder/ms-marco-MiniLM-L-6-v2`, and filters `status == "active"`.
6. **UI, Docker & Tests (`app.py`, `chat.py`, `Dockerfile`, `tests/test_pipeline.py`)**: Streamlit web UI with source & ticket tabs, interactive CLI, Docker build, and automated `pytest` suite.

## Evaluation Results (`eval.py`)

Evaluated across 25 benchmark questions (`22` in-scope across all 8 categories + `3` out-of-scope abstention tests) and PII masking checks:

### Retrieval Comparison (`k = 4`)

| Mode | Recall@1 | Recall@4 | MRR | Archived Leaks (`fee-002`) |
|---|---:|---:|---:|---:|
| `vector` | 1.000 | 1.000 | 1.000 | 0 |
| `hybrid` (Vector + BM25 + RRF) | 1.000 | 1.000 | 1.000 | 0 |
| `hybrid_rerank` (+ Cross-Encoder) | 1.000 | 1.000 | 1.000 | 0 |

### End-to-End Pipeline Metrics

| Metric | Score |
|---|---:|
| Intent Routing Accuracy | 100.0% (`1.0`) |
| In-Scope Answer Rate | 100.0% (`1.0`) |
| Out-of-Scope Abstention Rate | 100.0% (`1.0`) |
| Citation Presence Rate | 100.0% (`1.0`) |
| PII Masking Pass Rate | 100.0% (`1.0`) |

## Quickstart

### 1. Activate the virtual environment

```powershell
cd "c:\Users\HP\Downloads\project rag\support-bot"
.\.venv\Scripts\Activate.ps1
```

(To set up from scratch on another machine: `python -m venv .venv`, install `requirements.txt`, and run `python ingest.py`.)

### 2. Optional: Configure an LLM Provider

Copy `.env.example` to `.env` and add any API key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`), or run local Ollama. Without any key configured, the bot automatically uses the built-in offline grounded extractive synthesizer.

### 3. Run the Streamlit UI

```powershell
streamlit run app.py
```

### 4. Run the CLI or Retrieval Check

```powershell
python chat.py
python chat.py -q "What is the debit card annual fee in 2026?"
python query.py "how do I block my card?" -k 4 --mode hybrid_rerank
```

### 5. Run Evaluation & Tests

```powershell
python eval.py
pytest -v
```

### 6. Run with Docker

```bash
docker build -t nova-support-bot .
docker run -p 8501:8501 --env-file .env nova-support-bot
```
