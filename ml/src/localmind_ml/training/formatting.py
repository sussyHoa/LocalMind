"""SFT chat message formatting and overlength truncation safety guard."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from localmind_ml.data.schema import RagExample
from localmind_ml.prompts import build_rag_messages
from localmind_ml.text_processing import Chunk, normalize_vietnamese


def format_sft_example(
    example: RagExample,
    shared_dir: Path | None = None,
) -> dict[str, Any]:
    """Convert a RagExample into {messages: [system, user, assistant]} matching shared templates."""
    chunks = [
        Chunk(
            chunk_id=f"{example.example_id}-c{idx}",
            document_id=example.source_doc_id,
            source_name=str(ch.get("source_name", f"{example.source_doc_id}.txt")),
            chunk_index=idx,
            content_raw=str(ch.get("content_raw", "")),
            content_normalized=normalize_vietnamese(str(ch.get("content_raw", ""))),
            page_number=ch.get("page_number"),
            heading_path=ch.get("heading_path"),
        )
        for idx, ch in enumerate(example.chunks)
    ]
    messages = build_rag_messages(
        query=example.query,
        chunks=chunks,
        language=example.language,
        thinking=example.thinking,
        shared_dir=shared_dir,
    )
    messages.append({"role": "assistant", "content": example.reference_answer})
    return {"messages": messages, "example_id": example.example_id, "slice_name": example.slice_name}


def filter_overlength_examples(
    formatted: list[dict[str, Any]],
    token_counter: Callable[[dict[str, Any]], int],
    max_seq_length: int = 2048,
) -> tuple[list[dict[str, Any]], int]:
    """Drop examples exceeding max_seq_length instead of silently truncating target answers."""
    kept: list[dict[str, Any]] = []
    dropped = 0
    for item in formatted:
        if token_counter(item) <= max_seq_length:
            kept.append(item)
        else:
            dropped += 1
    return kept, dropped
