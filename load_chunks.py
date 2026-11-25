from pathlib import Path

from chunking import Chunk, chunk_markdown


def load_chunks() -> list[Chunk]:
    folder = Path("./data/handbook").glob("[0-9]*.md")
    chunks: list[Chunk] = []

    for file in folder:
        markdown = file.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(file.name, markdown))

    return [c for c in chunks if not c.archived]
