"""Grounded bilingual RAG prompt construction aligned with shared/prompt-templates.json."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from localmind_ml.contracts import load_prompt_templates
from localmind_ml.text_processing import Chunk

Language = Literal["vi", "en", "auto"]

_VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    flags=re.IGNORECASE,
)
_VI_STOPWORD_RE = re.compile(
    r"\b(?:la|cua|khong|trong|nhu|the|nao|bao|nhieu|duoc|cac|nhung|tai|lieu|cau|hoi|voi|nay|cho)\b",
    flags=re.IGNORECASE,
)


def _resolve_template_lang(language: Language, query: str = "") -> Literal["vi", "en"]:
    if language == "en":
        return "en"
    if language == "vi":
        return "vi"
    # Auto-detect query language for template headers
    if _VI_DIACRITIC_RE.search(query):
        return "vi"
    vi_hits = len(_VI_STOPWORD_RE.findall(query))
    return "vi" if vi_hits >= 2 else "en"


def _format_source_block(
    index: int,
    chunk: Chunk,
    templates: dict,
    lang_key: Literal["vi", "en"],
) -> str:
    meta_parts = [chunk.source_name]
    if chunk.page_number is not None:
        meta_parts.append(templates["page_label"][lang_key].format(page=chunk.page_number))
    if chunk.heading_path:
        meta_parts.append(chunk.heading_path)
    meta = " | ".join(meta_parts)
    header = templates["source_header_template"][lang_key].format(index=index, meta=meta)
    return f"{header}\n{chunk.content_raw.strip()}"


def build_rag_messages(
    query: str,
    chunks: list[Chunk],
    language: Language,
    thinking: bool = False,
    max_context_chars: int = 4400,
    shared_dir: Path | None = None,
) -> list[dict[str, str]]:
    """Build system/user chat messages with numbered citations and Qwen3 think control."""
    templates = load_prompt_templates(shared_dir)
    lang_key = _resolve_template_lang(language, query)
    system_prompt = templates["rag_system"][language]
    think_control = templates["think_control"]["on" if thinking else "off"]

    blocks: list[str] = []
    used_chars = 0
    for idx, chunk in enumerate(chunks, start=1):
        block = _format_source_block(idx, chunk, templates, lang_key)
        extra = len(block) + (2 if blocks else 0)
        if blocks and used_chars + extra > max_context_chars:
            break
        if not blocks and len(block) > max_context_chars:
            block = block[:max_context_chars]
        blocks.append(block)
        used_chars += len(block) + (2 if len(blocks) > 1 else 0)

    context_text = "\n\n".join(blocks)
    user_prompt = templates["rag_user_template"][lang_key].format(
        context=context_text,
        query=query.strip(),
        think_control=think_control,
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
