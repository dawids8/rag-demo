"""Ask the handbook a question: hybrid search -> rerank -> answer with citations."""

import sys

from answer import answer_question
from config import RERANK_DEPTH, TOP_K
from corpus import index_texts, load_chunks
from models import anthropic_client, embedding_model, reranker_model
from rerank import rerank_search


def ask(question: str) -> None:
    chunks = load_chunks()
    texts = index_texts(chunks, contextual=True)

    model = embedding_model()
    vectors = model.encode(texts).tolist()
    query_vec = model.encode(question).tolist()

    top = rerank_search(
        question, query_vec, vectors, texts, reranker_model(),
        k=TOP_K, depth=RERANK_DEPTH,
    )
    top_chunks = [chunks[i] for i, _ in top]

    result = answer_question(question, top_chunks, anthropic_client())
    print(result.answer)
    print("citations:", result.citations)


if __name__ == "__main__":
    ask(" ".join(sys.argv[1:]) or "What's the best pizza in New Jersey?")
