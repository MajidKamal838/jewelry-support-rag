"""Tests that run without Ollama: chunking, BM25, fusion, metrics, eval labels."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import config  # noqa: E402
from rag.chunking import chunk_markdown, load_chunks  # noqa: E402
from rag.metrics import hit_at_k, recall_at_k, reciprocal_rank  # noqa: E402
from rag.rerank import parse_score  # noqa: E402
from rag.retrieve import BM25, Hit, reciprocal_rank_fusion  # noqa: E402


def test_chunk_ids_are_stable():
    md = "# Title\n\n## Return Window\nThirty days.\n\n## How Refunds Work\nTo card."
    chunks = chunk_markdown("returns.md", md)
    assert [c.id for c in chunks] == ["returns.md#return-window", "returns.md#how-refunds-work"]
    assert chunks[0].text.startswith("Return Window")


def test_every_eval_label_points_to_a_real_chunk():
    ids = {c.id for c in load_chunks(config.DOCS_DIR)}
    for line in config.EVAL_PATH.read_text(encoding="utf-8").splitlines():
        for rel in json.loads(line)["relevant"]:
            assert rel in ids, f"unknown chunk id in eval set: {rel}"


def test_bm25_finds_exact_terms():
    docs = ["ring sizes 5 to 10", "shipping to the UAE", "silver care"]
    scores = BM25(docs).scores("UAE shipping")
    assert max(range(3), key=lambda i: scores[i]) == 1


def test_rrf_rewards_agreement():
    chunks = load_chunks(config.DOCS_DIR)[:3]
    a = [Hit(chunks[0], 1), Hit(chunks[1], 1), Hit(chunks[2], 1)]
    b = [Hit(chunks[1], 1), Hit(chunks[0], 1), Hit(chunks[2], 1)]
    fused = reciprocal_rank_fusion([a, b], k=3)
    assert fused[-1].chunk.id == chunks[2].id


def test_metrics():
    retrieved = ["a", "b", "c"]
    assert hit_at_k(retrieved, {"c"}, 2) == 0.0
    assert hit_at_k(retrieved, {"c"}, 3) == 1.0
    assert recall_at_k(retrieved, {"a", "z"}, 3) == 0.5
    assert reciprocal_rank(retrieved, {"b"}) == 0.5


def test_parse_score_handles_messy_llm_output():
    assert parse_score("8") == 8.0
    assert parse_score("Score: 10/10") == 10.0
    assert parse_score("I think it is relevant") is None
