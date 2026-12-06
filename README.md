# Jewelry Support RAG

A customer-support assistant for a handmade jewelry shop that answers questions **only from the shop's own documents** (products, shipping, returns, care, sizing) and cites its sources.

The focus of this project is not just "make a chatbot", but **measuring retrieval quality** and improving it step by step: keyword search → embeddings → hybrid search → LLM reranking, with an evaluation set to prove which step helps.

Runs 100% locally with [Ollama](https://ollama.com). No API keys, no cost.

## How it works

```
question
   │
   ├─► dense search (nomic-embed-text embeddings, cosine similarity)
   ├─► keyword search (BM25)
   │
   ▼
Reciprocal Rank Fusion  →  top 8 candidates
   │
   ▼
LLM reranker (gemma3:1b scores each passage 0–10)  →  top 3
   │
   ▼
answer generation with citations, "I don't know" when the docs don't say
```

| Part | File |
|---|---|
| Chunking by markdown section, stable chunk ids | `rag/chunking.py` |
| Embedding + JSON vector index | `rag/index.py` |
| Dense, BM25 and hybrid retrieval | `rag/retrieve.py` |
| LLM reranking (safe fallback if the model replies badly) | `rag/rerank.py` |
| Grounded answer with citations | `rag/answer.py` |
| hit@k, recall@k, MRR | `rag/metrics.py` |
| 20 labeled evaluation questions | `evals/questions.jsonl` |

## Setup

```bash
# 1. Install Ollama, then pull the two models
ollama pull gemma3:1b
ollama pull nomic-embed-text

# 2. Python environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

# 3. Build the index
python scripts/ingest.py
```

## Use it

```bash
python scripts/ask.py "Can I return a custom name necklace?"
python scripts/ask.py            # interactive mode
```

## Evaluate retrieval

```bash
python scripts/evaluate.py              # all methods, incl. LLM reranking
python scripts/evaluate.py --skip-rerank   # fast, no LLM calls
```

This writes `results/eval_report.md` with a table like:

| Method | hit@3 | recall@3 | MRR | sec/question |
|---|---|---|---|---|
| keyword | _run to fill_ | | | |
| dense | | | | |
| hybrid | | | | |
| hybrid+rerank | | | | |

The questions are written the way customers talk ("the package came broken", "when do I get my money back"), not with the words in the docs, so plain keyword search struggles on purpose.

## Tests

```bash
pytest
```

The tests run without Ollama: chunking, BM25, rank fusion, metrics, the reranker's score parser, and a check that every label in the evaluation set points to a real chunk.

## What I learned / next steps

- [ ] Add my measured results to the table above
- [ ] Try a cross-encoder reranker (e.g. `bge-reranker`) instead of the LLM and compare speed vs quality
- [ ] Evaluate answer quality too (faithfulness: does the answer only use the retrieved text?)
- [ ] Move the index to a vector database (Chroma) when the document set grows
