import math
import re
from collections import Counter
from statistics import mean

import snowballstemmer

_stemmer = snowballstemmer.stemmer("english")


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return _stemmer.stemWords(words)


def idf_table(chunk_texts: list[str]) -> dict[str, float]:
    """count how many chunks contain a word"""
    freq = {}
    N = len(chunk_texts)

    for chunk in chunk_texts:
        words = set(tokenize(chunk))

        for word in words:
            if word not in freq:
                freq[word] = 0
            freq[word] += 1

    return {word: math.log(N / count) for word, count in freq.items()}


def words_per_chunk(query: str, chunk_texts: list[str]) -> dict[int, dict[str, int]]:
    """for each chunk, get word and its freq for query words/tokens"""
    freq = {}
    # get tokens instead of doing split which may corrupt if wrongly done
    split_query = tokenize(query)

    for i, chunk in enumerate(chunk_texts):
        # Counter takes iterable which if sting then counts chars, so if we tokenize
        # and return array of strings, it will count strings instead
        cnt = Counter(tokenize(chunk))
        freq[i] = {}

        for word in split_query:
            freq[i][word] = cnt.get(word, 0)

    return freq


def bm25_search(
    query: str, chunk_texts: list[str], k: int, k1: float = 1.5, b: float = 0.75
) -> list[tuple[int, float]]:
    """Return the top-k (chunk index, BM25 score) pairs, best first."""
    res: list[tuple[int, float]] = []
    idf = idf_table(chunk_texts)
    counter = words_per_chunk(query, chunk_texts)

    # get len of a chunk's tokens instead
    avg_len = mean([len(tokenize(chunk)) for chunk in chunk_texts])

    for i, chunk in enumerate(chunk_texts):
        score = 0

        for word in tokenize(query):
            tf = counter[i].get(word, 0)

            score += (idf.get(word, 0) * tf * (k1 + 1)) / (
                tf + k1 * (1 - b + b * len(tokenize(chunk)) / avg_len)
            )

        res.append((i, score))

    res.sort(key=lambda x: x[1], reverse=True)
    return res[:k]
