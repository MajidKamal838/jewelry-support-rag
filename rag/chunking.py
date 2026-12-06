"""Split markdown documents into chunks, one chunk per '## ' section.

Each chunk gets a stable id like 'returns.md#how-refunds-work'.
Stable ids matter: the evaluation set points at these ids, so they
must not change when you re-run ingestion.
"""
import re
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Chunk:
    id: str
    source: str
    title: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "section"


def chunk_markdown(source: str, markdown: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    title = None
    lines: list[str] = []

    def flush():
        body = "\n".join(lines).strip()
        if title and body:
            chunks.append(Chunk(
                id=f"{source}#{slugify(title)}",
                source=source,
                title=title,
                # Put the heading inside the text: it helps the embedding
                # model understand what the section is about.
                text=f"{title}\n{body}",
            ))

    for line in markdown.splitlines():
        if line.startswith("## "):
            flush()
            title = line[3:].strip()
            lines = []
        elif line.startswith("# "):
            continue  # document title, not useful on its own
        else:
            lines.append(line)
    flush()
    return chunks


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8")))
    return chunks
