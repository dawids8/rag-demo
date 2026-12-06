"""Project-wide settings: paths and model names, kept in one place."""

from pathlib import Path

HANDBOOK_DIR = Path("data/handbook")
CONTEXTS_PATH = Path("data/contexts.json")

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "claude-haiku-5-5"

RERANK_DEPTH = 20  # hybrid candidates handed to the reranker
TOP_K = 5  # chunks sent to the LLM / scored by the eval
