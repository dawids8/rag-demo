"""Model and client loaders. Each loads once per program run (@cache), on first use."""

import os
from functools import cache

from anthropic import Anthropic
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import EMBEDDING_MODEL, RERANK_MODEL


@cache
def embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


@cache
def reranker_model() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL)


@cache
def anthropic_client() -> Anthropic:
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set; check your .env file")
    return Anthropic(api_key=api_key)
