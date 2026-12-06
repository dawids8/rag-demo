from anthropic import Anthropic
from pydantic import BaseModel

from chunking import Chunk

INSTRUCTIONS = (
    "You're reponsible for creating answers for given user's questions "
    "only from the provided chunks. If these chunks doesn't answer the question - say briefly that the handbook doesn't cover it"
    "empty citations are fine for I can't answer"
)


class Answer(BaseModel):
    answer: str
    citations: list[str]


def answer_question(question: str, chunks: list[Chunk], client: Anthropic) -> Answer:
    chunks_context = "\n\n".join(
        f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks
    )

    response = client.messages.parse(
        model="claude-haiku-5-5",
        max_tokens=2048,
        system=[
            {"type": "text", "text": INSTRUCTIONS},
            {
                "type": "text",
                "text": chunks_context,
            },
        ],
        messages=[{"role": "user", "content": question}],
        output_format=Answer,
    )

    parsed_output = response.parsed_output

    if parsed_output is None:
        raise RuntimeError(f"no valid output (stop_reason={response.stop_reason})")

    return parsed_output
