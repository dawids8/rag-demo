import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from sentence_transformers import CrossEncoder, SentenceTransformer

from eval_set import EVAL
from hybrid import hybrid_search
from load_chunks import load_chunks
from rerank import rerank
from similarity import cosine_search
from word import bm25_search


@dataclass
class Eval:
    question: str
    expected_chunk_ids: list[str]


@dataclass
class EvalResult:
    question: str
    expected: list[str]
    received: list[str]


MAX_K = 5


METHODS = ("cosine", "bm25", "hybrid", "rerank")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def run_eval(method: str = "cosine", is_contextual: bool = True) -> list[EvalResult]:
    """Embed everything once, search each question once with MAX_K using `method`."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")

    chunks = load_chunks()
    texts = [c.text for c in chunks]

    if is_contextual:
        ctx = {
            x["id"]: x
            for x in json.loads(Path("data/contexts.json").read_text(encoding="utf-8"))
        }
        texts = [
            f"{ctx[c.id]['context']}\n{c.text}\nKeywords: {', '.join(ctx[c.id]['keywords'])}"
            for c in chunks
        ]

    vectors = model.encode(texts).tolist()

    results = []
    for item in EVAL:
        question = item["q"]
        q_vec = model.encode(question).tolist()

        if method == "cosine":
            top = cosine_search(q_vec, vectors, k=MAX_K)
        elif method == "bm25":
            top = bm25_search(question, texts, k=MAX_K)
        elif method == "rerank":
            candidates = [
                i for i, _ in hybrid_search(q_vec, question, vectors, texts, k=20)
            ]

            top = rerank(
                question,
                candidates,
                texts,
                reranker,
            )[:MAX_K]

        else:
            top = hybrid_search(q_vec, question, vectors, texts, k=MAX_K)

        received = [chunks[i].id for i, _ in top]
        results.append(EvalResult(question, item["expected"], received))
    return results


def recall_at(results: list[EvalResult], k: int) -> float:
    """Average share of expected chunks found in the top k."""
    return mean(
        sum(x in r.received[:k] for x in r.expected) / len(r.expected) for r in results
    )


def print_misses(results: list[EvalResult]) -> None:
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
        single = [r for r in results if len(r.expected) == 1]
        print(
            f"{method:8} {recall_at(single, 1):>9.2f} {recall_at(results, 1):>5.2f} "
            f"{recall_at(results, 3):>5.2f} {recall_at(results, 5):>5.2f}"
        )

    # print("\nhybrid misses:")
    # print_misses(all_results["hybrid"])

    # print("\n cosine misses:")
    # print_misses(all_results["cosine"])

    # print("\n bm25 misses:")
    # print_misses(all_results["bm25"])

    print("\n rerank misses:")
    print_misses(all_results["rerank"])
