from dataclasses import dataclass
from pathlib import Path

from sentence_transformers import SentenceTransformer

from chunking import Chunk, chunk_markdown
from eval_set import EVAL
from similarity import search


@dataclass
class Eval:
    question: str
    expected_chunk_ids: list[str]


def evaluate(recall: int) -> list[bool]:
    res = []

    folder = Path("./data/handbook").glob("[0-9]*.md")
    chunks: list[Chunk] = []

    for file in folder:
        markdown = file.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(file.name, markdown))

    chunks = [c for c in chunks if not c.archived]
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    vectors = model.encode([c.text for c in chunks]).tolist()

    for item in EVAL:
        question = item["q"]
        expected = item["expected"]
        encoded = model.encode(question).tolist()
        search_result = search(encoded, vectors, k=recall)

        chunk_ids = [chunks[idx].id for idx, _ in search_result]

        res.append(all(x in chunk_ids for x in expected))

    return res
