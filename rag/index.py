"""Build and load the vector index.

The index is a plain JSON file: chunks plus their embedding vectors.
For a few hundred chunks this is fast enough and easy to inspect.
For large collections you would swap this for a vector database
(Chroma, Qdrant, pgvector) without changing the rest of the code.
"""
import json

import numpy as np

from . import config, llm
from .chunking import Chunk, load_chunks


def build_index(batch_size: int = 16) -> int:
    chunks = load_chunks(config.DOCS_DIR)
    vectors: list[list[float]] = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        # nomic-embed-text works best with a task prefix.
        vectors.extend(llm.embed([f"search_document: {c.text}" for c in batch]))

    payload = {
        "embed_model": config.EMBED_MODEL,
        "chunks": [c.to_dict() for c in chunks],
        "vectors": vectors,
    }
    config.INDEX_PATH.write_text(json.dumps(payload), encoding="utf-8")
    return len(chunks)


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        # Normalize once so that a dot product equals cosine similarity.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors / np.clip(norms, 1e-12, None)

    @classmethod
    def load(cls) -> "Index":
        if not config.INDEX_PATH.exists():
            raise FileNotFoundError("No index yet. Run: python scripts/ingest.py")
        data = json.loads(config.INDEX_PATH.read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in data["chunks"]]
        return cls(chunks, np.array(data["vectors"], dtype=np.float32))
