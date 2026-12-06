"""Reranking: a second, slower, more careful look at the top candidates.

The first retrieval step is fast but rough. Here the LLM reads each
(question, chunk) pair and gives a relevance score from 0 to 10.
Candidates are then re-sorted by that score.

Small models sometimes answer with extra words or nothing useful.
If a score can't be parsed we keep the chunk's original position,
so reranking can only reorder, never lose, results.
"""
import re

from . import llm
from .retrieve import Hit

PROMPT = """Rate how useful the passage is for answering the question.
Reply with ONE number from 0 (useless) to 10 (directly answers it). No other text.

Question: {question}

Passage:
{passage}

Score:"""

NUMBER = re.compile(r"\b(10|[0-9])\b")


def parse_score(text: str) -> float | None:
    m = NUMBER.search(text)
    return float(m.group(1)) if m else None


def rerank(question: str, hits: list[Hit], top_k: int) -> list[Hit]:
    scored = []
    for position, hit in enumerate(hits):
        raw = llm.chat(PROMPT.format(question=question, passage=hit.chunk.text))
        score = parse_score(raw)
        if score is None:
            score = -1.0  # unparseable: fall back to retrieval order
        # Sort by LLM score, break ties by original retrieval position.
        scored.append((score, -position, hit))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [Hit(h.chunk, s) for s, _, h in scored[:top_k]]
