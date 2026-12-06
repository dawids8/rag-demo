"""Loading the handbook: chunks, their LLM-written contexts, and the texts we index."""

import json

from chunking import Chunk, chunk_markdown
from config import CONTEXTS_PATH, HANDBOOK_DIR


def load_chunks(include_archived: bool = False) -> list[Chunk]:
    """Chunk every handbook page, in a stable (sorted) order."""
    chunks: list[Chunk] = []

    for page in sorted(HANDBOOK_DIR.glob("[0-9]*.md")):
        markdown = page.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(page.name, markdown))

    return [c for c in chunks if include_archived or not c.archived]


def load_contexts() -> dict[str, dict]:
    """Contexts and keywords written by contextualize.py, keyed by chunk id."""
    entries = json.loads(CONTEXTS_PATH.read_text(encoding="utf-8"))
    return {e["id"]: e for e in entries}


def index_texts(chunks: list[Chunk], contextual: bool = True) -> list[str]:
    """The text each chunk is searched by: plain, or context + text + keywords."""
    if not contextual:
        return [c.text for c in chunks]

    contexts = load_contexts()
    return [
        f"{contexts[c.id]['context']}\n{c.text}\n"
        f"Keywords: {', '.join(contexts[c.id]['keywords'])}"
        for c in chunks
    ]
