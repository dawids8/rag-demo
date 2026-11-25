import re
from dataclasses import dataclass


def slugify(s: str) -> str:
    s = "".join(c if c.isalnum() else "-" for c in s.lower())
    return re.sub(r"-+", "-", s).strip("-")  # collapse "--" and trim the ends


@dataclass
class Chunk:
    id: str  # e.g. "06-paid-time-off#carryover"
    source: str  # file name
    text: str  # "page title > section\n <section text>"
    archived: bool


def chunk_markdown(source: str, markdown: str) -> list[Chunk]:
    chunks = []
    file_name = source.split(".")[0].strip()
    sections = re.split(r"(?=^#{1,2}\s)", markdown, flags=re.MULTILINE)
    sections = [s.strip() for s in sections if s.strip()]
    page_title = None
    is_archived = False

    for section in sections:
        title, _, text = section.partition("\n")
        title = title.lstrip("#").strip()
        text = text.strip()
        header = title

        if page_title is None:
            page_title = title
            header = "Intro"
            is_archived = "ARCHIVED" in page_title

        text = page_title + " > " + header + " " + text
        normalized_id = file_name + "#" + slugify(header)
        chunks.append(Chunk(normalized_id, source, text, is_archived))

    return chunks
