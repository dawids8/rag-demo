"""The shared search index: built once, used by the pipeline (main.py) and the agent."""

from functools import cache

from chunking import Chunk
from config import RERANK_DEPTH, TOP_K
from corpus import index_texts, load_chunks
from models import embedding_model, reranker_model
from rerank import rerank_search


@cache
def _index() -> tuple[list[Chunk], list[str], list[list[float]]]:
    chunks = load_chunks()
    texts = index_texts(chunks, contextual=True)
    vectors = embedding_model().encode(texts).tolist()
    return chunks, texts, vectors


def retrieve(query: str, k: int = TOP_K, depth: int = RERANK_DEPTH) -> list[Chunk]:
    """Hybrid search -> rerank -> the top k chunks for `query`."""
    chunks, texts, vectors = _index()
    query_vec = embedding_model().encode(query).tolist()
    top = rerank_search(
        query, query_vec, vectors, texts, reranker_model(), k=k, depth=depth
    )
    return [chunks[i] for i, _ in top]
