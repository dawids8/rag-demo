"""Semantic search: rank chunk vectors by cosine similarity to the query vector."""

import math
from collections.abc import Sequence


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """How closely two vectors point the same way, ignoring length (1 same, 0 unrelated)."""
    dot_product = sum(x * y for x, y in zip(a, b, strict=True))
    return dot_product / (math.hypot(*a) * math.hypot(*b))


def cosine_search(
    query_vec: Sequence[float], vectors: Sequence[Sequence[float]], k: int
) -> list[tuple[int, float]]:
    """Return the top-k (chunk index, cosine score) pairs, best first."""
    scored = [(i, cosine(query_vec, vec)) for i, vec in enumerate(vectors)]
    scored.sort(key=lambda x: x[1], reverse=True)  # stable: ties keep chunk order
    return scored[:k]
