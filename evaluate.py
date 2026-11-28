from dataclasses import dataclass
from statistics import mean

from sentence_transformers import SentenceTransformer

from eval_set import EVAL
from load_chunks import load_chunks
from similarity import cosine_search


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


def run_eval() -> list[EvalResult]:
    """Embed everything once, search each question once with MAX_K."""
    chunks = load_chunks()

    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    vectors = model.encode([c.text for c in chunks]).tolist()

    results = []
    for item in EVAL:
        question = item["q"]
        q_vec = model.encode(question).tolist()
        top = cosine_search(q_vec, vectors, k=MAX_K)
        recieved = [chunks[i].id for i, _ in top]

        results.append(EvalResult(question, item["expected"], recieved))
    return results


def recall_at(results: list[EvalResult], k: int) -> float:
    """Average share of expected chunks found in the top k."""
    return mean(
        sum(x in r.received[:k] for x in r.expected) / len(r.expected) for r in results
    )
