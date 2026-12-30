"""Bilingual Grounded RAG dataset builder with PII scrubbing and zero-leakage group split."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

from localmind_ml.contracts import load_prompt_templates
from localmind_ml.data.schema import RagExample

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+84|0)(?:\s|-|\.)?\d{2,3}(?:\s|-|\.)?\d{3}(?:\s|-|\.)?\d{3,4}(?!\d)")
_CCCD_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")


def detect_pii(text: str) -> list[str]:
    """Return sorted list of PII pattern categories detected in text."""
    hits: set[str] = set()
    if _EMAIL_RE.search(text):
        hits.add("email")
    if _PHONE_RE.search(text):
        hits.add("phone")
    if _CCCD_RE.search(text):
        hits.add("cccd")
    return sorted(hits)


def _example_has_pii(example: RagExample) -> bool:
    texts = [example.query, example.reference_answer]
    for ch in example.chunks:
        texts.append(str(ch.get("content_raw", "")))
    return any(detect_pii(t) for t in texts)


def _neutral_source_name(canonical_doc_id: str) -> str:
    """Derive a neutral filename without slice/label prefixes to prevent shortcut learning."""
    digest = hashlib.sha256(canonical_doc_id.encode("utf-8")).hexdigest()[:10]
    return f"doc_{digest}.txt"


def _window_context_around_answer(context: str, answer_text: str, answer_start: int | None, max_chars: int = 950) -> str | None:
    """Return a <= max_chars slice containing the full answer_text, or None if not found."""
    context = context.strip()
    if not context:
        return None
    if len(context) <= max_chars:
        return context if answer_text in context else None
    pos = answer_start if (answer_start is not None and 0 <= answer_start < len(context)) else context.find(answer_text)
    if pos < 0:
        pos = context.find(answer_text)
    if pos < 0:
        return None
    end_pos = pos + len(answer_text)
    if len(answer_text) > max_chars:
        return None
    pad = (max_chars - len(answer_text)) // 2
    start = max(0, pos - pad)
    stop = min(len(context), start + max_chars)
    if stop < end_pos:
        stop = min(len(context), end_pos)
        start = max(0, stop - max_chars)
    window = context[start:stop].strip()
    return window if answer_text in window else None


def group_split_by_doc_id(
    examples: list[RagExample],
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> dict[Literal["train", "val", "test"], list[RagExample]]:
    """Split examples strictly by source_doc_id to guarantee zero document leakage."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    by_doc: dict[str, list[RagExample]] = defaultdict(list)
    for ex in examples:
        by_doc[ex.source_doc_id].append(ex)

    doc_ids = sorted(by_doc.keys())
    rng = random.Random(seed)
    rng.shuffle(doc_ids)

    n_docs = len(doc_ids)
    n_train = int(round(n_docs * ratios[0]))
    n_val = int(round(n_docs * ratios[1]))
    if n_docs >= 3:
        n_val = max(1, n_val)
        n_train = min(n_train, n_docs - n_val - 1)
        n_train = max(1, n_train)

    train_ids = set(doc_ids[:n_train])
    val_ids = set(doc_ids[n_train : n_train + n_val])

    splits: dict[Literal["train", "val", "test"], list[RagExample]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for doc_id in sorted(by_doc.keys()):
        target: Literal["train", "val", "test"]
        if doc_id in train_ids:
            target = "train"
        elif doc_id in val_ids:
            target = "val"
        else:
            target = "test"
        splits[target].extend(sorted(by_doc[doc_id], key=lambda e: e.example_id))

    return splits


def attach_in_split_distractors(
    splits: dict[Literal["train", "val", "test"], list[RagExample]],
    distractors_per_example: int = 1,
    seed: int = 42,
    shared_dir: Path | None = None,
) -> dict[Literal["train", "val", "test"], list[RagExample]]:
    """Augment each split with distractor chunks sampled STRICTLY from other docs in the SAME split."""
    rng = random.Random(seed)
    tpl = load_prompt_templates(shared_dir)
    updated: dict[Literal["train", "val", "test"], list[RagExample]] = {}

    for split_name in ("train", "val", "test"):
        items = splits[split_name]
        pool: list[tuple[str, dict[str, Any]]] = []
        seen_docs: set[str] = set()
        for ex in items:
            if ex.source_doc_id not in seen_docs and ex.chunks:
                seen_docs.add(ex.source_doc_id)
                pool.append((ex.source_doc_id, dict(ex.chunks[0])))

        new_items: list[RagExample] = []
        for ex in items:
            candidates = [ch for doc_id, ch in pool if doc_id != ex.source_doc_id]
            k = min(distractors_per_example, len(candidates))
            if k == 0:
                new_items.append(ex)
                continue
            distractors = [dict(ch) for ch in rng.sample(candidates, k=k)]
            if ex.is_unanswerable:
                chunks = [dict(ch) for ch in ex.chunks] + distractors
                rng.shuffle(chunks)
                new_items.append(ex.model_copy(update={"chunks": chunks}))
            else:
                gold_idx_old = (ex.expected_citations[0] - 1) if ex.expected_citations else 0
                gold_chunk = dict(ex.chunks[gold_idx_old])
                chunks = distractors + [gold_chunk]
                rng.shuffle(chunks)
                new_gold_idx = next(i + 1 for i, ch in enumerate(chunks) if ch is gold_chunk)
                tag_tpl = tpl["citation_tag"][ex.language]
                old_tag = tag_tpl.format(index=gold_idx_old + 1)
                new_tag = tag_tpl.format(index=new_gold_idx)
                new_ref = ex.reference_answer.replace(old_tag, new_tag)
                new_items.append(
                    ex.model_copy(
                        update={
                            "chunks": chunks,
                            "expected_citations": [new_gold_idx],
                            "reference_answer": new_ref,
                        }
                    )
                )
        updated[split_name] = new_items
    return updated


def _write_jsonl(path: Path, examples: list[RagExample]) -> str:
    lines = [
        json.dumps(ex.model_dump(), ensure_ascii=False, sort_keys=True)
        for ex in examples
    ]
    payload = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_sft_dataset(
    examples: list[RagExample],
    output_dir: Path,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    add_in_split_distractors: bool = False,
) -> dict[str, Any]:
    """Scrub PII, split strictly by doc_id, optionally add in-split distractors, and write JSONL snapshot."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clean: list[RagExample] = []
    pii_dropped = 0
    for ex in examples:
        if _example_has_pii(ex):
            pii_dropped += 1
        else:
            clean.append(ex)

    splits = group_split_by_doc_id(clean, seed=seed, ratios=ratios)
    if add_in_split_distractors:
        splits = attach_in_split_distractors(splits, distractors_per_example=2, seed=seed)

    split_hashes: dict[str, str] = {}
    split_counts: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        split_hashes[split_name] = _write_jsonl(output_dir / f"{split_name}.jsonl", splits[split_name])
        split_counts[split_name] = len(splits[split_name])

    snapshot_hasher = hashlib.sha256()
    for split_name in ("train", "val", "test"):
        snapshot_hasher.update(f"{split_name}:{split_hashes[split_name]}\n".encode("utf-8"))

    all_final = splits["train"] + splits["val"] + splits["test"]
    slice_counts = dict(sorted(Counter(ex.slice_name for ex in all_final).items()))
    manifest: dict[str, Any] = {
        "seed": seed,
        "ratios": list(ratios),
        "total_examples": len(all_final),
        "pii_dropped": pii_dropped,
        "split_counts": split_counts,
        "slice_counts": slice_counts,
        "split_sha256": split_hashes,
        "snapshot_sha256": snapshot_hasher.hexdigest(),
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _assemble_cross_lingual_from_parallel(
    vi_parallel: list[dict[str, Any]],
    en_parallel: list[dict[str, Any]],
    limit: int,
    shared_dir: Path | None = None,
) -> list[RagExample]:
    """Pair parallel VI/EN rows (same ID) to create genuine cross-lingual RAG examples."""
    tpl = load_prompt_templates(shared_dir)
    vi_by_id = {str(r.get("id", i)): r for i, r in enumerate(vi_parallel)}
    en_by_id = {str(r.get("id", i)): r for i, r in enumerate(en_parallel)}
    shared_ids = sorted(set(vi_by_id.keys()) & set(en_by_id.keys()))
    out: list[RagExample] = []

    for idx, qid in enumerate(shared_ids[:limit]):
        vr = vi_by_id[qid]
        er = en_by_id[qid]
        if idx % 2 == 0:
            # VI query over EN context, answered in VI
            ans_list = vr.get("answers", {}).get("text") or []
            if not ans_list or not ans_list[0]:
                continue
            ans_en = (er.get("answers", {}).get("text") or [""])[0]
            en_start = (er.get("answers", {}).get("answer_start") or [None])[0]
            ctx = _window_context_around_answer(str(er["context"]), str(ans_en), en_start)
            if not ctx:
                continue
            doc_id = f"xquad:{qid}"
            tag = tpl["citation_tag"]["vi"].format(index=1)
            out.append(
                RagExample(
                    example_id=f"cross-vi-en-{idx:05d}",
                    source_doc_id=doc_id,
                    slice_name="cross_lingual",
                    language="vi",
                    query=str(vr["question"]).strip(),
                    chunks=[{"source_name": _neutral_source_name(doc_id), "content_raw": ctx, "page_number": 1}],
                    reference_answer=f"{str(ans_list[0]).strip()} {tag}.",
                    expected_citations=[1],
                    is_unanswerable=False,
                    thinking=False,
                )
            )
        else:
            # EN query over VI context, answered in EN
            ans_list = er.get("answers", {}).get("text") or []
            if not ans_list or not ans_list[0]:
                continue
            ans_vi = (vr.get("answers", {}).get("text") or [""])[0]
            vi_start = (vr.get("answers", {}).get("answer_start") or [None])[0]
            ctx = _window_context_around_answer(str(vr["context"]), str(ans_vi), vi_start)
            if not ctx:
                continue
            doc_id = f"xquad:{qid}"
            tag = tpl["citation_tag"]["en"].format(index=1)
            out.append(
                RagExample(
                    example_id=f"cross-en-vi-{idx:05d}",
                    source_doc_id=doc_id,
                    slice_name="cross_lingual",
                    language="en",
                    query=str(er["question"]).strip(),
                    chunks=[{"source_name": _neutral_source_name(doc_id), "content_raw": ctx, "page_number": 1}],
                    reference_answer=f"{str(ans_list[0]).strip()} {tag}.",
                    expected_citations=[1],
                    is_unanswerable=False,
                    thinking=False,
                )
            )
    return out


def _assemble_from_qa_rows(
    vi_rows: list[dict[str, Any]],
    en_rows: list[dict[str, Any]],
    target_size: int,
    seed: int,
    shared_dir: Path | None = None,
    cross_lingual_examples: list[RagExample] | None = None,
) -> list[RagExample]:
    """Assemble examples using canonical source_doc_id and neutral filenames (distractors added post-split)."""
    rng = random.Random(seed)
    tpl = load_prompt_templates(shared_dir)
    has_cross = bool(cross_lingual_examples)
    if has_cross:
        n_vi = int(target_size * 0.45)
        n_en = int(target_size * 0.20)
        n_cross = int(target_size * 0.15)
        n_abst = max(1, target_size - n_vi - n_en - n_cross)
    else:
        n_vi = int(target_size * 0.55)
        n_en = int(target_size * 0.25)
        n_cross = 0
        n_abst = max(1, target_size - n_vi - n_en)

    def _has_answer(row: dict[str, Any]) -> bool:
        texts = row.get("answers", {}).get("text") or []
        return bool(texts and str(texts[0]).strip())

    vi_ans = [r for r in vi_rows if _has_answer(r)]
    vi_unans = [r for r in vi_rows if not _has_answer(r)]
    en_ans = [r for r in en_rows if _has_answer(r)]
    en_unans = [r for r in en_rows if not _has_answer(r)]

    rng.shuffle(vi_ans)
    rng.shuffle(vi_unans)
    rng.shuffle(en_ans)
    rng.shuffle(en_unans)

    examples: list[RagExample] = []

    def _add_answerable(
        rows: list[dict[str, Any]],
        limit: int,
        slice_name: str,
        lang: Literal["vi", "en"],
        canonical_prefix: str,
    ) -> None:
        tag_tpl = tpl["citation_tag"][lang]
        added = 0
        for idx, row in enumerate(rows):
            if added >= limit:
                break
            raw_title = str(row.get("title") or f"doc_{idx}").strip()
            doc_id = f"{canonical_prefix}:{raw_title}"
            answer_text = str(row["answers"]["text"][0]).strip()
            starts = row.get("answers", {}).get("answer_start") or [None]
            ans_start = starts[0] if starts else None
            gold_ctx = _window_context_around_answer(str(row["context"]), answer_text, ans_start, max_chars=950)
            if not gold_ctx:
                continue
            cite = tag_tpl.format(index=1)
            examples.append(
                RagExample(
                    example_id=f"{slice_name}-{added:05d}",
                    source_doc_id=doc_id,
                    slice_name=slice_name,  # type: ignore[arg-type]
                    language=lang,
                    query=str(row["question"]).strip(),
                    chunks=[{"source_name": _neutral_source_name(doc_id), "content_raw": gold_ctx, "page_number": 1}],
                    reference_answer=f"{answer_text} {cite}.",
                    expected_citations=[1],
                    is_unanswerable=False,
                    thinking=False,
                )
            )
            added += 1

    _add_answerable(vi_ans, n_vi, "vi_qa", "vi", "vi")
    _add_answerable(en_ans, n_en, "en_qa", "en", "en")

    if cross_lingual_examples and n_cross > 0:
        examples.extend(cross_lingual_examples[:n_cross])

    abst_vi = vi_unans[: int(n_abst * 0.7)]
    abst_en = en_unans[: n_abst - len(abst_vi)]
    for idx, row in enumerate(abst_vi):
        raw_title = str(row.get("title") or f"doc_{idx}").strip()
        doc_id = f"vi:{raw_title}"
        examples.append(
            RagExample(
                example_id=f"abst-vi-{idx:05d}",
                source_doc_id=doc_id,
                slice_name="abstention",
                language="vi",
                query=str(row["question"]).strip(),
                chunks=[{"source_name": _neutral_source_name(doc_id), "content_raw": str(row["context"])[:950], "page_number": 1}],
                reference_answer=tpl["abstention_phrase"]["vi"],
                expected_citations=[],
                is_unanswerable=True,
                thinking=False,
            )
        )
    for idx, row in enumerate(abst_en):
        raw_title = str(row.get("title") or f"doc_{idx}").strip()
        doc_id = f"en:{raw_title}"
        examples.append(
            RagExample(
                example_id=f"abst-en-{idx:05d}",
                source_doc_id=doc_id,
                slice_name="abstention",
                language="en",
                query=str(row["question"]).strip(),
                chunks=[{"source_name": _neutral_source_name(doc_id), "content_raw": str(row["context"])[:950], "page_number": 1}],
                reference_answer=tpl["abstention_phrase"]["en"],
                expected_citations=[],
                is_unanswerable=True,
                thinking=False,
            )
        )

    return examples


def fetch_and_assemble_free_dataset(
    output_dir: Path,
    target_size: int = 2000,
    seed: int = 42,
    vi_dataset: str = "taidng/UIT-ViQuAD2.0",
    en_dataset: str = "rajpurkar/squad_v2",
) -> dict[str, Any]:
    """Download open HF QA datasets (100% free) and build the zero-leakage SFT snapshot."""
    from datasets import load_dataset

    vi_ds = load_dataset(vi_dataset, split="train").shuffle(seed=seed)
    en_ds = load_dataset(en_dataset, split="train").shuffle(seed=seed)
    vi_rows = list(vi_ds.select(range(min(len(vi_ds), target_size * 4))))
    en_rows = list(en_ds.select(range(min(len(en_ds), target_size * 4))))

    cross_examples: list[RagExample] = []
    try:
        xq_vi = load_dataset("google/xquad", "xquad.vi", split="validation")
        xq_en = load_dataset("google/xquad", "xquad.en", split="validation")
        cross_examples = _assemble_cross_lingual_from_parallel(
            list(xq_vi), list(xq_en), limit=int(target_size * 0.15)
        )
    except Exception:
        cross_examples = []

    examples = _assemble_from_qa_rows(
        vi_rows,
        en_rows,
        target_size=target_size,
        seed=seed,
        cross_lingual_examples=cross_examples or None,
    )
    return build_sft_dataset(
        examples,
        output_dir=output_dir,
        seed=seed,
        add_in_split_distractors=True,
    )


def augment_training_abstentions(
    train_examples: list[RagExample],
    val_examples: list[RagExample],
    test_examples: list[RagExample],
    vi_unanswerable_rows: list[dict[str, Any]],
    en_unanswerable_rows: list[dict[str, Any]],
    add_vi: int = 350,
    add_en: int = 200,
    distractors_per_example: int = 2,
    seed: int = 42,
    shared_dir: Path | None = None,
) -> tuple[list[RagExample], dict[str, int]]:
    """Append unseen VI/EN unanswerable rows strictly to train_examples (zero val/test doc leakage)."""
    rng = random.Random(seed)
    tpl = load_prompt_templates(shared_dir)
    forbidden_docs = {ex.source_doc_id for ex in val_examples} | {ex.source_doc_id for ex in test_examples}
    seen_questions = {ex.query.strip().lower() for ex in train_examples}

    train_pool: list[tuple[str, dict[str, Any]]] = []
    seen_pool_docs: set[str] = set()
    for ex in train_examples:
        if ex.source_doc_id not in seen_pool_docs and ex.chunks:
            seen_pool_docs.add(ex.source_doc_id)
            train_pool.append((ex.source_doc_id, dict(ex.chunks[0])))

    pii_dropped = 0
    vi_added = 0
    en_added = 0
    augmented: list[RagExample] = list(train_examples)

    def _add_rows(
        rows: list[dict[str, Any]],
        lang: Literal["vi", "en"],
        limit: int,
    ) -> int:
        nonlocal pii_dropped
        pool = list(rows)
        rng.shuffle(pool)
        added = 0
        for idx, row in enumerate(pool):
            if added >= limit:
                break
            answers = row.get("answers", {}).get("text") or []
            if answers and str(answers[0]).strip():
                continue
            raw_title = str(row.get("title") or f"aug_{lang}_{idx}").strip()
            doc_id = f"{lang}:{raw_title}"
            if doc_id in forbidden_docs:
                continue
            question = str(row.get("question", "")).strip()
            if not question or question.lower() in seen_questions:
                continue
            ctx = str(row.get("context", "")).strip()[:950]
            if not ctx:
                continue
            if detect_pii(ctx) or detect_pii(question):
                pii_dropped += 1
                continue
            candidates = [
                {**dict(ch), "source_name": _neutral_source_name(p_doc_id)}
                for p_doc_id, ch in train_pool
                if p_doc_id != doc_id
            ]
            k = min(distractors_per_example, len(candidates))
            gold_chunk = {"source_name": _neutral_source_name(doc_id), "content_raw": ctx, "page_number": 1}
            chunks = [gold_chunk] + [dict(ch) for ch in rng.sample(candidates, k=k)]
            rng.shuffle(chunks)
            augmented.append(
                RagExample(
                    example_id=f"abst-v2-{lang}-{added:05d}",
                    source_doc_id=doc_id,
                    slice_name="abstention",
                    language=lang,
                    query=question,
                    chunks=chunks,
                    reference_answer=tpl["abstention_phrase"][lang],
                    expected_citations=[],
                    is_unanswerable=True,
                    thinking=False,
                )
            )
            seen_questions.add(question.lower())
            added += 1
        return added

    vi_added = _add_rows(vi_unanswerable_rows, "vi", add_vi)
    en_added = _add_rows(en_unanswerable_rows, "en", add_en)
    return augmented, {"vi_added": vi_added, "en_added": en_added, "pii_dropped": pii_dropped}

