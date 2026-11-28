import math
from collections.abc import Sequence


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot_prod = sum(x * y for x, y in zip(a, b, strict=True))

    a_len = math.hypot(*a)
    b_len = math.hypot(*b)

    return dot_prod / (a_len * b_len)


def cosine_search(
    query: Sequence[float], chunks: Sequence[Sequence[float]], k: int
) -> list[tuple[int, float]]:
    arr = [(cosine(query, chunk), i) for i, chunk in enumerate(chunks)]
    arr.sort(key=lambda x: x[0], reverse=True)
    return [(i, score) for score, i in arr[:k]]
