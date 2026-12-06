"""Split handbook pages into chunks: one per `##` section, with a breadcrumb."""

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    id: str  # e.g. "06-paid-time-off#carryover"
    source: str  # file name, e.g. "06-paid-time-off.md"
    text: str  # "Page title > Section <section text>"
    archived: bool
    context: str | None = None  # filled in by contextualize.py
    keywords: list[str] | None = None  # filled in by contextualize.py


def slugify(text: str) -> str:
    text = "".join(c if c.isalnum() else "-" for c in text.lower())
    return re.sub(r"-+", "-", text).strip("-")  # collapse "--" and trim the ends


def is_table(text: str) -> bool:
    return bool(re.search(r"^\s*\|.+\|\s*$", text, re.MULTILINE))


def table_to_sentences(table: str) -> str:
    """Turn each Markdown table row into "Header: value, …." so words sit next to numbers."""
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in table.strip().splitlines()
        if line.strip()
    ]
    headers = rows[0]

    return "\n".join(
        ", ".join(f"{header}: {value}" for header, value in zip(headers, row)) + "."
        for row in rows[2:]  # rows[1] is the |---| separator
    )


def chunk_markdown(source: str, markdown: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    page_id = source.split(".")[0].strip()
    sections = re.split(r"(?=^#{1,2}\s)", markdown, flags=re.MULTILINE)
    sections = [s.strip() for s in sections if s.strip()]
    page_title = None
    archived = False

    for section in sections:
        heading, _, body = section.partition("\n")
        heading = heading.lstrip("#").strip()
        body = body.strip()
        section_title = heading

        if page_title is None:  # the "# Title" section
            page_title = heading
            section_title = "Intro"
            archived = "ARCHIVED" in page_title

        if not body:  # a heading with nothing under it is not a chunk
            continue

        if is_table(body):
            body = table_to_sentences(body)

        text = page_title + " > " + section_title + " " + body
        chunk_id = page_id + "#" + slugify(section_title)
        chunks.append(Chunk(chunk_id, source, text, archived))

    return chunks
