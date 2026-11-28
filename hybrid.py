from collections.abc import Sequence

from similarity import cosine_search
from word import bm25_search


def rrf(ranked_lists: list[list[int]], k_rrf: int = 60) -> list[tuple[int, float]]:
    """Fuse ranked lists of chunk indices (best first) into (index, rrf_score), best first."""
    scores: dict[int, float] = {}

    for list in ranked_lists:
        # rank is the chunk's index/score in a list, where idx is chunk id
        # e.g. chunk id 2 at index 0 means chunk id 2 has highest relevance
        for rank, idx in enumerate(list, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1 / (k_rrf + rank)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(
    q_vec: Sequence[float],
    query: str,
    vectors: Sequence[Sequence[float]],
    chunk_texts: list[str],
    k: int,
    depth: int = 20,
) -> list[tuple[int, float]]:
    """Run cosine and BM25 to `depth` each, fuse with RRF, return the top k."""
    cosine_res = cosine_search(q_vec, vectors, depth)
    bm25_res = bm25_search(query, chunk_texts, depth)

    cosine_mapped = [x[0] for x in cosine_res]
    bm25_mapped = [x[0] for x in bm25_res]
    rrf_res = rrf([cosine_mapped, bm25_mapped])

    return rrf_res[:k]
