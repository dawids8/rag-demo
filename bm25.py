"""Keyword search with BM25: IDF (how rare a word is) x TF (how much a chunk uses it)."""

import math
import re
from collections import Counter
from statistics import mean

import snowballstemmer

_stemmer = snowballstemmer.stemmer("english")


def tokenize(text: str) -> list[str]:
    """Lowercase, split into letters/digits, then stem (budgets -> budget).

    Chunks and queries must both go through this, so their words match.
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    return _stemmer.stemWords(words)


def idf_table(texts: list[str]) -> dict[str, float]:
    """For every word: log(N / number of chunks containing it). Rare words weigh more."""
    doc_count: Counter[str] = Counter()

    for text in texts:
        doc_count.update(set(tokenize(text)))  # each chunk counts a word once

    n = len(texts)
    return {word: math.log(n / count) for word, count in doc_count.items()}


def bm25_search(
    query: str, texts: list[str], k: int, k1: float = 1.5, b: float = 0.75
) -> list[tuple[int, float]]:
    """Return the top-k (chunk index, BM25 score) pairs, best first.

    k1: how quickly repeated mentions saturate. b: how strongly long chunks are discounted.
    """
    idf = idf_table(texts)
    query_tokens = tokenize(query)
    chunk_tokens = [tokenize(text) for text in texts]
    avg_len = mean(len(tokens) for tokens in chunk_tokens)

    scored: list[tuple[int, float]] = []
    for i, tokens in enumerate(chunk_tokens):
        counts = Counter(tokens)  # a Counter of a *string* would count characters
        length_norm = 1 - b + b * len(tokens) / avg_len
        score = 0.0

        for word in query_tokens:
            tf = counts.get(word, 0)
            score += idf.get(word, 0) * tf * (k1 + 1) / (tf + k1 * length_norm)

        scored.append((i, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]
