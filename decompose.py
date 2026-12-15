"""Query decomposition workflow: split the question, retrieve per part, answer once.

Always exactly 2 LLM calls (split + answer); retrieval in between is local code.
"""

from dataclasses import dataclass

from anthropic.types import Usage
from pydantic import BaseModel

from answer import generate_answer
from chunking import Chunk
from config import LLM_MODEL
from models import anthropic_client
from retrieval import retrieve

SPLIT_INSTRUCTIONS = (
    "Split the user's question into independent sub-questions that can each be searched "
    "on their own. If it is already a single question, return it unchanged as the only item. "
    "Do not answer it."
)


class SubQuestions(BaseModel):
    sub_questions: list[str]


@dataclass
class DecomposeRun:
    answer: str
    sub_questions: list[str]
    input_tokens: int
    output_tokens: int


def split_question(question: str) -> tuple[list[str], Usage]:
    response = anthropic_client().messages.parse(
        model=LLM_MODEL,
        max_tokens=512,
        system=SPLIT_INSTRUCTIONS,
        messages=[{"role": "user", "content": question}],
        output_format=SubQuestions,
    )
    if response.parsed_output is None or not response.parsed_output.sub_questions:
        return [question], response.usage  # fall back to the original question
    return response.parsed_output.sub_questions, response.usage


def merge_chunks(chunk_lists: list[list[Chunk]]) -> list[Chunk]:
    """Concatenate, keeping each chunk once (first occurrence wins)."""
    seen: set[str] = set()
    merged: list[Chunk] = []
    for chunks in chunk_lists:
        for chunk in chunks:
            if chunk.id not in seen:
                seen.add(chunk.id)
                merged.append(chunk)
    return merged


def run_decompose(question: str) -> DecomposeRun:
    sub_questions, split_usage = split_question(question)
    chunks = merge_chunks([retrieve(q) for q in sub_questions])
    answer, answer_usage = generate_answer(
        question, chunks, anthropic_client()
    )  # original question

    return DecomposeRun(
        answer=answer.answer,
        sub_questions=sub_questions,
        input_tokens=split_usage.input_tokens + answer_usage.input_tokens,
        output_tokens=split_usage.output_tokens + answer_usage.output_tokens,
    )


if __name__ == "__main__":
    import sys

    run = run_decompose(
        " ".join(sys.argv[1:])
        or "When do promotions happen and how do they connect to performance reviews?"
    )
    print("SUB-QUESTIONS:", run.sub_questions)
    print("ANSWER:", run.answer)
    print(f"tokens={run.input_tokens}+{run.output_tokens}")
