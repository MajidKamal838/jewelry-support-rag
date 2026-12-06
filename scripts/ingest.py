"""Chunk the documents, embed them with Ollama and save the index.

Usage: python scripts/ingest.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import config  # noqa: E402
from rag.index import build_index  # noqa: E402

if __name__ == "__main__":
    n = build_index()
    print(f"Indexed {n} chunks with {config.EMBED_MODEL} -> {config.INDEX_PATH}")
