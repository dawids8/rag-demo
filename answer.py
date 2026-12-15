"""Generation: answer a question from retrieved chunks, citing the chunk ids used."""

from anthropic import Anthropic
from anthropic.types import Usage
from pydantic import BaseModel

from chunking import Chunk
from config import LLM_MODEL

INSTRUCTIONS = (
    "Answer the user's question using only the provided chunks. "
    "If the chunks don't answer it, say briefly that the handbook doesn't cover it. "
    "Cite the id of every chunk you used; citations may be empty only when you can't answer."
)


class Answer(BaseModel):
    answer: str
    citations: list[str]  # chunk ids


def generate_answer(
    question: str, chunks: list[Chunk], client: Anthropic
) -> tuple[Answer, Usage]:
    """Answer from the given chunks; also return the call's token usage (for evals)."""
    chunks_context = "\n\n".join(
        f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks
    )

    response = client.messages.parse(
        model=LLM_MODEL,
        max_tokens=2048,
        system=[
            {"type": "text", "text": INSTRUCTIONS},
            {"type": "text", "text": chunks_context},
        ],
        messages=[{"role": "user", "content": question}],
        output_format=Answer,
    )

    if response.parsed_output is None:
        raise RuntimeError(f"no valid output (stop_reason={response.stop_reason})")

    return response.parsed_output, response.usage


def answer_question(question: str, chunks: list[Chunk], client: Anthropic) -> Answer:
    answer, _ = generate_answer(question, chunks, client)
    return answer
