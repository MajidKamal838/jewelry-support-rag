"""Retrieval evaluation metrics.

For each question we know which chunk(s) contain the answer.
- hit@k:    did at least one correct chunk appear in the top k?
- recall@k: what share of the correct chunks appeared in the top k?
- MRR:      1 / rank of the first correct chunk (1.0 = always first).
"""


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(r in relevant for r in retrieved[:k]) else 0.0


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(relevant.intersection(retrieved[:k])) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, r in enumerate(retrieved, start=1):
        if r in relevant:
            return 1.0 / rank
    return 0.0


def summarize(rows: list[dict], k: int) -> dict:
    n = max(len(rows), 1)
    return {
        f"hit@{k}": sum(hit_at_k(r["retrieved"], r["relevant"], k) for r in rows) / n,
        f"recall@{k}": sum(recall_at_k(r["retrieved"], r["relevant"], k) for r in rows) / n,
        "MRR": sum(reciprocal_rank(r["retrieved"], r["relevant"]) for r in rows) / n,
    }
