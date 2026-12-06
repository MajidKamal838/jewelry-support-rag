"""Ask the support assistant a question.

Usage:
    python scripts/ask.py "Can I return earrings?"
    python scripts/ask.py --no-rerank "Do you ship to Qatar?"
    python scripts/ask.py            # interactive mode
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.answer import answer  # noqa: E402
from rag.index import Index  # noqa: E402
from rag.retrieve import Retriever  # noqa: E402


def run(retriever: Retriever, question: str, use_rerank: bool) -> None:
    text, hits = answer(retriever, question, use_rerank=use_rerank)
    print(f"\n{text}\n")
    print("Sources:")
    for h in hits:
        print(f"  - {h.chunk.id}  (score {h.score:.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    retriever = Retriever(Index.load())
    if args.question:
        run(retriever, " ".join(args.question), not args.no_rerank)
    else:
        print("Ask a question (empty line to quit).")
        while q := input("> ").strip():
            run(retriever, q, not args.no_rerank)
