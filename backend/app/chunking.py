"""Text normalization and word-based chunking."""

import hashlib
import re
from dataclasses import dataclass

CHUNK_SIZE = 200  # words per chunk
CHUNK_OVERLAP = 40  # words shared between neighbouring chunks


@dataclass(frozen=True)
class Section:
    """A logical part of a document (a PDF page, a DOCX heading, or the whole text)."""

    index: int
    text: str
    page_number: int | None = None
    heading: str | None = None


@dataclass(frozen=True)
class Chunk:
    """A searchable passage of a document."""

    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    page_number: int | None = None
    heading: str | None = None


def normalize_text(text: str) -> str:
    """Normalize line endings and whitespace while keeping paragraph breaks.

    Byte-order marks are dropped: a UTF-8 BOM at the start of a .txt/.md
    file (common from Windows editors) would otherwise stick to the first
    word, changing the document ID and showing up in chunk text.
    """
    text = (
        text.replace("\ufeff", "")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\x00", "")
    )
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def content_hash(content: str) -> str:
    """SHA-256 of the text. Used as the document ID, so re-uploads are idempotent."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _chunk_id(document_id: str, section_index: int, chunk_index: int, text: str) -> str:
    source = f"{document_id}:{section_index}:{chunk_index}:{text}"
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def chunk_section(
    section: Section,
    *,
    document_id: str,
    starting_chunk_index: int = 0,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split one section into overlapping word windows."""
    # bool is an int subclass and floats slice badly, so require real ints
    # (chunk_size=True used to mean 1-word chunks; 2.5 crashed slicing).
    for name, value in (
        ("chunk_size", chunk_size),
        ("chunk_overlap", chunk_overlap),
        ("starting_chunk_index", starting_chunk_index),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")
    if starting_chunk_index < 0:
        raise ValueError("starting_chunk_index must not be negative.")

    words = section.text.split()
    chunks: list[Chunk] = []
    step = chunk_size - chunk_overlap
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        text = " ".join(words[start:end])
        chunk_index = starting_chunk_index + len(chunks)
        chunks.append(
            Chunk(
                chunk_id=_chunk_id(document_id, section.index, chunk_index, text),
                document_id=document_id,
                chunk_index=chunk_index,
                text=text,
                page_number=section.page_number,
                heading=section.heading,
            )
        )
        if end == len(words):
            break
        start += step

    return chunks
