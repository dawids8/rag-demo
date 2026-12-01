import json
import os
from dataclasses import asdict
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

from load_chunks import load_chunks

load_dotenv()

api_key = os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("ANTHROPIC_API_KEY is not set; check your .env file")

client = Anthropic(api_key=api_key)

INSTRUCTIONS = (
    "You will be given a document and one chunk from it. Write one or two sentences "
    "that situate the chunk within the document, to improve search retrieval of the chunk. "
    "Reply with only that context."
)


class ChunkSchema(BaseModel):
    context: str
    keywords: list[str]


def contextualize(page_text: str, chunk_text: str) -> ChunkSchema:
    response = client.messages.parse(
        model="claude-haiku-5-5",
        max_tokens=2048,  # at 140 it was cutting off
        system=[
            {"type": "text", "text": INSTRUCTIONS},
            {
                "type": "text",
                "text": f"<document>\n{page_text}\n</document>",
                "cache_control": {"type": "ephemeral"},
            },  # cache everything up to here
        ],
        messages=[{"role": "user", "content": f"<chunk>\n{chunk_text}\n</chunk>"}],
        output_format=ChunkSchema,
    )

    if response.parsed_output is None:
        raise RuntimeError(f"no valid output (stop_reason={response.stop_reason})")

    return response.parsed_output


def contextualize_to_file():
    path = Path("data/contexts.json")
    if path.exists():
        print("data/contexts.json file already exists")
        return

    chunks = load_chunks()
    page_texts = {}

    for chunk in chunks:
        chunk_source = chunk.source
        if chunk_source not in page_texts:
            page_texts[chunk_source] = Path(f"data/handbook/{chunk_source}").read_text(
                encoding="utf-8"
            )

        res = contextualize(page_texts[chunk_source], chunk.text)
        chunk.context = res.context
        chunk.keywords = res.keywords

    with open("data/contexts.json", "w", encoding="utf-8") as file:
        json.dump(chunks, file, default=asdict, indent=4)


def main():
    contextualize_to_file()


if __name__ == "__main__":
    main()
