"""Indexing step: an LLM writes context + keywords for each chunk, saved to contexts.json."""

import json
from dataclasses import asdict

from anthropic import Anthropic
from pydantic import BaseModel

from config import CONTEXTS_PATH, HANDBOOK_DIR, LLM_MODEL
from corpus import load_chunks
from models import anthropic_client

INSTRUCTIONS = (
    "You will be given a document and one chunk from it. Write one or two sentences "
    "that situate the chunk within the document, to improve search retrieval of the chunk. "
    "Reply with only that context."
)


class ChunkContext(BaseModel):
    context: str
    keywords: list[str]


def contextualize(page_text: str, chunk_text: str, client: Anthropic) -> ChunkContext:
    response = client.messages.parse(
        model=LLM_MODEL,
        max_tokens=2048,  # at 140 it was cutting off
        system=[
            {"type": "text", "text": INSTRUCTIONS},
            {
                "type": "text",
                "text": f"<document>\n{page_text}\n</document>",
                "cache_control": {"type": "ephemeral"},  # cache everything up to here
            },
        ],
        messages=[{"role": "user", "content": f"<chunk>\n{chunk_text}\n</chunk>"}],
        output_format=ChunkContext,
    )

    if response.parsed_output is None:
        raise RuntimeError(f"no valid output (stop_reason={response.stop_reason})")

    return response.parsed_output


def build_contexts_file() -> None:
    """Contextualize every chunk, page by page (so each page's cached prefix is reused)."""
    if CONTEXTS_PATH.exists():
        print(f"{CONTEXTS_PATH} already exists")
        return

    client = anthropic_client()
    chunks = load_chunks()
    page_texts: dict[str, str] = {}

    for chunk in chunks:
        if chunk.source not in page_texts:
            page_texts[chunk.source] = (HANDBOOK_DIR / chunk.source).read_text(
                encoding="utf-8"
            )

        result = contextualize(page_texts[chunk.source], chunk.text, client)
        chunk.context = result.context
        chunk.keywords = result.keywords

    CONTEXTS_PATH.write_text(
        json.dumps([asdict(c) for c in chunks], indent=4), encoding="utf-8"
    )


if __name__ == "__main__":
    build_contexts_file()
