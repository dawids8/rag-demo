"""Retrieval eval: recall@k for each search method on the questions in eval_set.py."""

from dataclasses import dataclass
from statistics import mean

from bm25 import bm25_search
from config import RERANK_DEPTH, TOP_K
from corpus import index_texts, load_chunks
from cosine import cosine_search
from eval_set import EVAL
from hybrid import hybrid_search
from models import embedding_model, reranker_model
from rerank import rerank_search

METHODS = ("cosine", "bm25", "hybrid", "rerank")


@dataclass
class EvalResult:
    question: str
    expected: list[str]  # chunk ids that should come back
    received: list[str]  # top TOP_K chunk ids, best first


def run_eval(method: str = "cosine", contextual: bool = True) -> list[EvalResult]:
    """Embed every chunk once, then search each eval question once with `method`."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")

    chunks = load_chunks()
    valid_ids = {c.id for c in chunks}
    for item in EVAL:  # fail loudly on test-set typos
        for chunk_id in item["expected"]:
            assert chunk_id in valid_ids, f"unknown chunk id in eval_set: {chunk_id}"

    texts = index_texts(chunks, contextual)
    model = embedding_model()
    vectors = model.encode(texts).tolist()

    results = []
    for item in EVAL:
        query = item["q"]
        query_vec = model.encode(query).tolist()

        if method == "cosine":
            top = cosine_search(query_vec, vectors, k=TOP_K)
        elif method == "bm25":
            top = bm25_search(query, texts, k=TOP_K)
        elif method == "hybrid":
            top = hybrid_search(query, query_vec, vectors, texts, k=TOP_K)
        else:  # "rerank"
            top = rerank_search(
                query, query_vec, vectors, texts, reranker_model(),
                k=TOP_K, depth=RERANK_DEPTH,
            )

        received = [chunks[i].id for i, _ in top]
        results.append(EvalResult(query, item["expected"], received))
    return results


def recall_at(results: list[EvalResult], k: int) -> float:
    """Average share of expected chunks found in the top k."""
    return mean(
        sum(x in r.received[:k] for x in r.expected) / len(r.expected) for r in results
    )


def print_misses(results: list[EvalResult]) -> None:
    """Questions whose #1 result is none of the expected chunks."""
    for r in results:
        if not any(x in r.received[:1] for x in r.expected):
            print(f"MISS @1  {r.question}")
            print(f"         expected: {r.expected}")
            print(f"         got:      {r.received[0]}")


if __name__ == "__main__":
    print(f"{'method':8} {'singles@1':>9} {'@1':>5} {'@3':>5} {'@5':>5}")
    all_results = {}
    for method in METHODS:
        results = run_eval(method)
        all_results[method] = results
        singles = [r for r in results if len(r.expected) == 1]
        print(
            f"{method:8} {recall_at(singles, 1):>9.2f} {recall_at(results, 1):>5.2f} "
            f"{recall_at(results, 3):>5.2f} {recall_at(results, 5):>5.2f}"
        )

    for method in METHODS:
        print(f"\n{method} misses:")
        print_misses(all_results[method])
