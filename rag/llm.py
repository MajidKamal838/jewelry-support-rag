"""Tiny client for a local Ollama server (no API keys, runs offline)."""
import requests

from . import config


class OllamaError(RuntimeError):
    pass


def _post(path: str, payload: dict, timeout: int = 120) -> dict:
    try:
        r = requests.post(f"{config.OLLAMA_URL}{path}", json=payload, timeout=timeout)
    except requests.ConnectionError as e:
        raise OllamaError(
            f"Cannot reach Ollama at {config.OLLAMA_URL}. Is it running? (ollama serve)"
        ) from e
    if r.status_code != 200:
        raise OllamaError(f"Ollama {path} failed ({r.status_code}): {r.text[:300]}")
    return r.json()


def embed(texts: list[str]) -> list[list[float]]:
    data = _post("/api/embed", {"model": config.EMBED_MODEL, "input": texts})
    return data["embeddings"]


def chat(prompt: str, system: str | None = None, temperature: float = 0.0) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    data = _post("/api/chat", {
        "model": config.CHAT_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    })
    return data["message"]["content"].strip()
