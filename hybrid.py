"""Hybrid search: run cosine and BM25, then fuse their rankings with RRF."""

from collections.abc import Sequence

from bm25 import bm25_search
from cosine import cosine_search


def rrf(ranked_lists: list[list[int]], k_rrf: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: each list adds 1 / (k_rrf + rank) to a chunk's score.

    Ranks, not raw scores, so methods with different score scales combine fairly.
    """
    scores: dict[int, float] = {}

    for ranked in ranked_lists:
        for rank, chunk_index in enumerate(ranked, start=1):
            scores[chunk_index] = scores.get(chunk_index, 0.0) + 1 / (k_rrf + rank)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(
    query: str,
    query_vec: Sequence[float],
    vectors: Sequence[Sequence[float]],
    texts: list[str],
    k: int,
    depth: int = 20,
) -> list[tuple[int, float]]:
    """Run cosine and BM25 to `depth` each, fuse with RRF, return the top k."""
    cosine_ranked = [i for i, _ in cosine_search(query_vec, vectors, depth)]
    bm25_ranked = [i for i, _ in bm25_search(query, texts, depth)]
    return rrf([cosine_ranked, bm25_ranked])[:k]
