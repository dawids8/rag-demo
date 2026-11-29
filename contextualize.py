import os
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
        max_tokens=150,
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

    print(response.usage)
    if response.parsed_output is None:
        raise RuntimeError(f"no valid output (stop_reason={response.stop_reason})")

    return response.parsed_output


def main():
    chunks = load_chunks()

    file_name = "03-compensation-bands.md"
    comp_bands_chunks = [chunk for chunk in chunks if chunk.source == file_name]
    page_text = Path(f"data/handbook/{file_name}").read_text(encoding="utf-8")

    ctx = contextualize(page_text, comp_bands_chunks[2].text)
    print(ctx.context)
    print(ctx.keywords)


if __name__ == "__main__":
    main()
