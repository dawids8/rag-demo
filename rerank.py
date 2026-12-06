"""Reranking: a cross-encoder reads (query, chunk) together and scores the fit."""

from collections.abc import Sequence

from sentence_transformers import CrossEncoder

from hybrid import hybrid_search


def rerank(
    query: str, candidates: list[int], texts: list[str], model: CrossEncoder
) -> list[tuple[int, float]]:
    """Score each candidate chunk against the query; return (index, score), best first.

    predict() keeps the order of `pairs`, so zip lines each score up with its chunk index.
    """
    pairs = [(query, texts[i]) for i in candidates]
    scores = model.predict(pairs)

    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [(i, float(s)) for i, s in ranked]


def rerank_search(
    query: str,
    query_vec: Sequence[float],
    vectors: Sequence[Sequence[float]],
    texts: list[str],
    model: CrossEncoder,
    k: int,
    depth: int = 20,
) -> list[tuple[int, float]]:
    """Two-stage retrieval: hybrid search to `depth` candidates, rerank, keep the top k."""
    candidates = [i for i, _ in hybrid_search(query, query_vec, vectors, texts, k=depth)]
    return rerank(query, candidates, texts, model)[:k]
