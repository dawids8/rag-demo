from pathlib import Path

from sentence_transformers import SentenceTransformer

from chunking import Chunk, chunk_markdown
from similarity import search


def main():
    # print(evaluate(3))
    folder = Path("./data/handbook").glob("[0-9]*.md")
    chunks: list[Chunk] = []

    for file in folder:
        markdown = file.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(file.name, markdown))

    chunks = [c for c in chunks if not c.archived]
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    vectors = model.encode([c.text for c in chunks]).tolist()

    q = model.encode("How are employees below their salary band handled?").tolist()

    for i, score in search(q, vectors, k=3):
        print(f"{score:.3f}  {chunks[i].id}")


if __name__ == "__main__":
    main()
