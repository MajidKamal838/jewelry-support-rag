"""Generate a grounded answer from retrieved chunks, with citations."""
from . import config, llm
from .rerank import rerank
from .retrieve import Hit, Retriever

SYSTEM = (
    "You are a customer support assistant for Handcrafted Bazaar, a handmade jewelry shop. "
    "Answer ONLY from the context. If the context does not contain the answer, say: "
    "\"I don't know, please contact support.\" Keep answers short and cite sources like [returns.md#return-window]."
)


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.chunk.id}]\n{h.chunk.text}" for h in hits)


def answer(retriever: Retriever, question: str, use_rerank: bool = True) -> tuple[str, list[Hit]]:
    hits = retriever.hybrid(question, k=config.RETRIEVE_K)
    hits = rerank(question, hits, config.FINAL_K) if use_rerank else hits[:config.FINAL_K]
    prompt = f"Context:\n{build_context(hits)}\n\nQuestion: {question}\nAnswer:"
    return llm.chat(prompt, system=SYSTEM), hits
