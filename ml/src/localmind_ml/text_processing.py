"""Vietnamese text normalization and recursive chunking aligned with shared/."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from localmind_ml.contracts import load_chunking_config

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class Chunk:
    """Single text chunk stored by both ml/ and app/."""

    chunk_id: str
    document_id: str
    source_name: str
    chunk_index: int
    content_raw: str
    content_normalized: str
    page_number: int | None = None
    heading_path: str | None = None


def normalize_vietnamese(text: str) -> str:
    """Lowercase, map đ/Đ -> d, strip NFD combining marks, and collapse whitespace."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    lowercased = stripped.lower()
    return _WHITESPACE_RE.sub(" ", lowercased).strip()


def _recursive_split(text: str, separators: list[str], chunk_size: int) -> list[str]:
    """Split text into pieces <= chunk_size using separator hierarchy."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    for sep in separators:
        if sep in text:
            parts = text.split(sep)
            reconstructed: list[str] = []
            for idx, part in enumerate(parts):
                segment = part if idx == 0 else f"{sep}{part}"
                if segment.strip():
                    reconstructed.append(segment)
            if len(reconstructed) > 1:
                result: list[str] = []
                remaining_seps = separators[separators.index(sep) + 1 :]
                for seg in reconstructed:
                    if len(seg.strip()) <= chunk_size:
                        result.append(seg)
                    else:
                        result.extend(_recursive_split(seg, remaining_seps, chunk_size))
                return result

    # Hard character split fallback when no separator applies
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _snap_overlap_tail(text: str, max_overlap: int) -> str:
    """Take up to max_overlap trailing chars snapped forward to a whitespace boundary."""
    if max_overlap <= 0 or not text:
        return ""
    if len(text) <= max_overlap:
        return text.strip()
    raw_tail = text[-max_overlap:]
    ws_idx = raw_tail.find(" ")
    if 0 <= ws_idx < len(raw_tail) - 1:
        return raw_tail[ws_idx + 1 :].strip()
    return raw_tail.strip()


def _merge_with_overlap(pieces: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Merge fine pieces up to chunk_size, carrying trailing overlap chars forward."""
    if not pieces:
        return []
    merged: list[str] = []
    current = ""

    for piece in pieces:
        piece_clean = piece.strip()
        if not piece_clean:
            continue
        if not current:
            current = piece_clean[:chunk_size]
            continue

        candidate = f"{current} {piece_clean}" if piece.startswith(" ") else f"{current}{piece}"
        candidate = candidate.strip()
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            merged.append(current)
            budget = chunk_size - len(piece_clean) - 1
            tail = _snap_overlap_tail(current, min(overlap, max(0, budget))) if budget > 0 else ""
            if tail:
                current = f"{tail} {piece_clean}".strip()
            else:
                current = piece_clean[:chunk_size]

    if current:
        merged.append(current)
    return merged


def chunk_document(
    text: str,
    source_name: str,
    document_id: str,
    page_number: int | None = None,
    heading_path: str | None = None,
    shared_dir: Path | None = None,
) -> list[Chunk]:
    """Split a document into overlapping Chunks using shared/chunking-config.json."""
    if not text or not text.strip():
        return []
    text = unicodedata.normalize("NFC", text)
    cfg = load_chunking_config(shared_dir)
    chunk_size = int(cfg["chunk_size_chars"])
    overlap = int(cfg["chunk_overlap_chars"])
    separators = list(cfg["separators"])

    pieces = _recursive_split(text, separators, chunk_size)
    raw_chunks = _merge_with_overlap(pieces, chunk_size, overlap)

    chunks: list[Chunk] = []
    for idx, raw in enumerate(raw_chunks):
        raw_clean = raw.strip()
        if not raw_clean:
            continue
        page_tag = f"p{page_number}" if page_number is not None else "p0"
        chunks.append(
            Chunk(
                chunk_id=f"{document_id}-{page_tag}-{idx}",
                document_id=document_id,
                source_name=source_name,
                chunk_index=idx,
                content_raw=raw_clean,
                content_normalized=normalize_vietnamese(raw_clean),
                page_number=page_number,
                heading_path=heading_path,
            )
        )
    return chunks
