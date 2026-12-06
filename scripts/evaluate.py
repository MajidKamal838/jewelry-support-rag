"""Compare retrieval methods on the labeled question set.

Methods:
  keyword        BM25 only
  dense          embeddings only
  hybrid         dense + keyword fused with Reciprocal Rank Fusion
  hybrid+rerank  hybrid, then the LLM reranks the top candidates

Writes a markdown table to results/eval_report.md.
Usage: python scripts/evaluate.py [--skip-rerank]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import config  # noqa: E402
from rag.index import Index  # noqa: E402
from rag.metrics import summarize  # noqa: E402
from rag.rerank import rerank  # noqa: E402
from rag.retrieve import Retriever  # noqa: E402

K = config.FINAL_K


def load_questions() -> list[dict]:
    lines = config.EVAL_PATH.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def main(skip_rerank: bool) -> None:
    retriever = Retriever(Index.load())
    questions = load_questions()

    methods = {
        "keyword": lambda q: retriever.keyword(q, K),
        "dense": lambda q: retriever.dense(q, K),
        "hybrid": lambda q: retriever.hybrid(q, K),
    }
    if not skip_rerank:
        methods["hybrid+rerank"] = lambda q: rerank(q, retriever.hybrid(q, config.RETRIEVE_K), K)

    report = [
        "# Retrieval evaluation",
        "",
        f"{len(questions)} questions · embed model `{config.EMBED_MODEL}` · "
        f"rerank model `{config.CHAT_MODEL}` · k = {K}",
        "",
        f"| Method | hit@{K} | recall@{K} | MRR | sec/question |",
        "|---|---|---|---|---|",
    ]
    misses: dict[str, list[str]] = {}

    for name, fn in methods.items():
        rows, start = [], time.time()
        for item in questions:
            retrieved = [h.chunk.id for h in fn(item["question"])]
            relevant = set(item["relevant"])
            rows.append({"retrieved": retrieved, "relevant": relevant})
            if not relevant.intersection(retrieved):
                misses.setdefault(name, []).append(item["question"])
        per_q = (time.time() - start) / len(questions)
        m = summarize(rows, K)
        report.append(
            f"| {name} | {m[f'hit@{K}']:.2f} | {m[f'recall@{K}']:.2f} | {m['MRR']:.2f} | {per_q:.2f} |"
        )
        print(f"{name:14s} {m}")

    report += ["", "## Missed questions (no correct chunk in top k)", ""]
    for name, qs in misses.items():
        report.append(f"**{name}**")
        report += [f"- {q}" for q in qs]
        report.append("")

    config.RESULTS_DIR.mkdir(exist_ok=True)
    out = config.RESULTS_DIR / "eval_report.md"
    out.write_text("\n".join(report), encoding="utf-8")
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-rerank", action="store_true", help="faster, no LLM calls")
    main(parser.parse_args().skip_rerank)
