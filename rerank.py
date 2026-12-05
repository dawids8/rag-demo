from sentence_transformers import CrossEncoder


def rerank(
    query: str, candidates: list[int], chunk_texts: list[str], model: CrossEncoder
) -> list[tuple[int, float]]:
    """Score each candidate chunk against the query; return (index, score), best first."""
    pairs = [(query, chunk_texts[i]) for i in candidates]
    scores = model.predict(pairs)

    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [(i, float(s)) for i, s in ranked]
