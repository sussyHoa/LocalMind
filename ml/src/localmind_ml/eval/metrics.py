"""Deterministic offline scorers for bilingual Grounded RAG responses."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Literal

from localmind_ml.text_processing import normalize_vietnamese

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_VI_CITATION_RE = re.compile(r"\[Nguồn\s*#\s*(\d+)\]")
_EN_CITATION_RE = re.compile(r"\[Source\s*#\s*(\d+)\]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[a-z0-9]+")

_VI_ABSTENTION_MARKERS = (
    "khong chua du thong tin",
    "khong cung cap thong tin",
    "khong co thong tin",
    "tai lieu khong de cap",
    "khong du thong tin",
    "khong the tra loi dua tren tai lieu",
)
_EN_ABSTENTION_MARKERS = (
    "do not contain enough information",
    "does not contain enough information",
    "not contain sufficient information",
    "no information in the provided",
    "cannot answer based on the provided",
    "not mentioned in the provided",
)


@dataclass(frozen=True)
class EvalRecord:
    """Single model prediction paired with its ground-truth metadata."""

    example_id: str
    slice_name: str
    target_lang: Literal["vi", "en"]
    num_chunks: int
    is_unanswerable: bool
    reference_answer: str
    predicted_answer: str


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated overall and per-slice evaluation metrics."""

    overall: dict[str, float]
    by_slice: dict[str, dict[str, float]]
    artifact_size_mb: float
    eval_decode_tps: float


def strip_thinking_blocks(text: str) -> str:
    """Remove <think>...</think> spans so scorers judge only the visible response."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def score_citation_validity(response: str, num_chunks: int, lang: Literal["vi", "en"]) -> bool:
    """Return True iff visible response has >=1 citation in expected format with all indices in 1..num_chunks."""
    visible = strip_thinking_blocks(response)
    pattern = _VI_CITATION_RE if lang == "vi" else _EN_CITATION_RE
    matches = pattern.findall(visible)
    if not matches or num_chunks <= 0:
        return False
    return all(1 <= int(raw_idx) <= num_chunks for raw_idx in matches)


def score_faithfulness_f1(response: str, reference: str) -> float:
    """Normalized token-overlap F1 between visible response and reference answer."""
    pred_clean = _VI_CITATION_RE.sub("", _EN_CITATION_RE.sub("", strip_thinking_blocks(response)))
    ref_clean = _VI_CITATION_RE.sub("", _EN_CITATION_RE.sub("", strip_thinking_blocks(reference)))
    pred_tokens = _WORD_RE.findall(normalize_vietnamese(pred_clean))
    ref_tokens = _WORD_RE.findall(normalize_vietnamese(ref_clean))
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def _is_abstention_text(visible: str) -> bool:
    norm = normalize_vietnamese(visible)
    return any(m in norm for m in _VI_ABSTENTION_MARKERS) or any(
        m in norm for m in _EN_ABSTENTION_MARKERS
    )


def score_abstention(response: str, is_unanswerable: bool) -> bool:
    """Return True iff abstention behavior matches ground-truth answerability."""
    visible = strip_thinking_blocks(response)
    abstained = _is_abstention_text(visible)
    return abstained if is_unanswerable else not abstained


def score_language_compliance(response: str, target_lang: Literal["vi", "en"]) -> bool:
    """Reject responses with >=1% CJK leakage or empty visible text."""
    visible = strip_thinking_blocks(response)
    if not visible:
        return False
    total_chars = max(1, len(visible.replace(" ", "")))
    cjk_count = len(_CJK_RE.findall(visible))
    if cjk_count / total_chars >= 0.01:
        return False
    if target_lang not in ("vi", "en"):
        return False
    return True


def _score_bucket(records: list[EvalRecord]) -> dict[str, float]:
    if not records:
        return {}
    answerable = [r for r in records if not r.is_unanswerable]
    unanswerable = [r for r in records if r.is_unanswerable]
    metrics: dict[str, float] = {
        "answer_faithfulness_f1": sum(
            score_faithfulness_f1(r.predicted_answer, r.reference_answer) for r in records
        )
        / len(records),
        "language_compliance": sum(
            1.0 if score_language_compliance(r.predicted_answer, r.target_lang) else 0.0
            for r in records
        )
        / len(records),
    }
    if answerable:
        metrics["citation_format_valid"] = sum(
            1.0 if score_citation_validity(r.predicted_answer, r.num_chunks, r.target_lang) else 0.0
            for r in answerable
        ) / len(answerable)
    if unanswerable:
        metrics["abstention_accuracy"] = sum(
            1.0 if score_abstention(r.predicted_answer, True) else 0.0 for r in unanswerable
        ) / len(unanswerable)
    return metrics


def evaluate_predictions(
    records: list[EvalRecord],
    artifact_size_mb: float,
    eval_decode_tps: float,
) -> EvalSummary:
    """Compute overall and per-slice evaluation metrics."""
    grouped: dict[str, list[EvalRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.slice_name].append(rec)

    by_slice = {slice_name: _score_bucket(items) for slice_name, items in sorted(grouped.items())}
    overall = _score_bucket(records)
    return EvalSummary(
        overall=overall,
        by_slice=by_slice,
        artifact_size_mb=artifact_size_mb,
        eval_decode_tps=eval_decode_tps,
    )
