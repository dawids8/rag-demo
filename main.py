# from evaluate import recall_at, run_eval
import json
import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder, SentenceTransformer

from answer import answer_question
from hybrid import hybrid_search
from load_chunks import load_chunks
from rerank import rerank

load_dotenv()

api_key = os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("ANTHROPIC_API_KEY is not set; check your .env file")

client = Anthropic(api_key=api_key)


def main():
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    chunks = load_chunks()
    chunks_context = {
        x["id"]: x
        for x in json.loads(Path("data/contexts.json").read_text(encoding="utf-8"))
    }

    texts = [
        f"{chunks_context[c.id]['context']}\n{c.text}\nKeywords: {', '.join(chunks_context[c.id]['keywords'])}"
        for c in chunks
    ]

    vectors = model.encode(texts).tolist()

    query = "What's the best pizza in New Jersey?"
    q_vec = model.encode(query).tolist()

    hybrid_res = hybrid_search(q_vec, query, vectors, texts, 20)
    candidates = [i for i, _ in hybrid_res]
    top = rerank(query, candidates, texts, reranker)
    top_chunks = [chunks[i] for i, _ in top]

    print(answer_question(query, top_chunks, client))


if __name__ == "__main__":
    main()
