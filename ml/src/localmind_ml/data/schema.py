"""Pydantic data contract for bilingual Grounded RAG examples."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SliceName = Literal["vi_qa", "en_qa", "cross_lingual", "abstention"]
LangCode = Literal["vi", "en"]


class RagExample(BaseModel):
    """Single supervised fine-tuning or evaluation example."""

    example_id: str = Field(min_length=1)
    source_doc_id: str = Field(min_length=1)
    slice_name: SliceName
    language: LangCode
    query: str = Field(min_length=1)
    chunks: list[dict[str, Any]] = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    expected_citations: list[int] = Field(default_factory=list)
    is_unanswerable: bool = False
    thinking: bool = False
