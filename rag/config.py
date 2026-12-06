"""Settings in one place. Override any of them with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"
INDEX_PATH = ROOT / "data" / "index.json"
EVAL_PATH = ROOT / "evals" / "questions.jsonl"
RESULTS_DIR = ROOT / "results"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemma3:1b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# How many chunks the first (fast) retrieval step returns,
# and how many survive after reranking.
RETRIEVE_K = int(os.getenv("RETRIEVE_K", "8"))
FINAL_K = int(os.getenv("FINAL_K", "3"))
