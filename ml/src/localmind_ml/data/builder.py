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
) -> dict[str, Any]:
    """Scrub PII, split strictly by doc_id, write JSONL files, and return deterministic manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clean: list[RagExample] = []
    pii_dropped = 0
    for ex in examples:
        if _example_has_pii(ex):
            pii_dropped += 1
        else:
            clean.append(ex)

    splits = group_split_by_doc_id(clean, seed=seed, ratios=ratios)
    split_hashes: dict[str, str] = {}
    split_counts: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        split_hashes[split_name] = _write_jsonl(output_dir / f"{split_name}.jsonl", splits[split_name])
        split_counts[split_name] = len(splits[split_name])

    snapshot_hasher = hashlib.sha256()
    for split_name in ("train", "val", "test"):
        snapshot_hasher.update(f"{split_name}:{split_hashes[split_name]}\n".encode("utf-8"))

    slice_counts = dict(sorted(Counter(ex.slice_name for ex in clean).items()))
    manifest: dict[str, Any] = {
        "seed": seed,
        "ratios": list(ratios),
        "total_examples": len(clean),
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


def _sample_distractors(
    pool: list[tuple[str, str]],
    exclude_doc_id: str,
    count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    candidates = [item for item in pool if item[0] != exclude_doc_id]
    if not candidates:
        return []
    chosen = rng.sample(candidates, k=min(count, len(candidates)))
    return [
        {"source_name": f"{doc_id}.txt", "content_raw": ctx[:950], "page_number": 1}
        for doc_id, ctx in chosen
    ]


def _assemble_from_qa_rows(
    vi_rows: list[dict[str, Any]],
    en_rows: list[dict[str, Any]],
    target_size: int,
    seed: int,
    shared_dir: Path | None = None,
) -> list[RagExample]:
    """Assemble 4 balanced slices (vi_qa 45%, en_qa 20%, cross_lingual 15%, abstention 20%)."""
    rng = random.Random(seed)
    tpl = load_prompt_templates(shared_dir)
    n_vi = int(target_size * 0.45)
    n_en = int(target_size * 0.20)
    n_cross = int(target_size * 0.15)
    n_abst = max(1, target_size - n_vi - n_en - n_cross)

    vi_ans = [r for r in vi_rows if r.get("answers", {}).get("text")]
    vi_unans = [r for r in vi_rows if not r.get("answers", {}).get("text")]
    en_ans = [r for r in en_rows if r.get("answers", {}).get("text")]
    en_unans = [r for r in en_rows if not r.get("answers", {}).get("text")]

    rng.shuffle(vi_ans)
    rng.shuffle(vi_unans)
    rng.shuffle(en_ans)
    rng.shuffle(en_unans)

    vi_pool = [(str(r.get("title", f"vi-{i}")), str(r["context"])) for i, r in enumerate(vi_rows[:500])]
    en_pool = [(str(r.get("title", f"en-{i}")), str(r["context"])) for i, r in enumerate(en_rows[:500])]

    examples: list[RagExample] = []

    def _add_answerable(rows: list[dict[str, Any]], limit: int, slice_name: str, lang: Literal["vi", "en"], pool: list[tuple[str, str]], prefix: str) -> None:
        tag_tpl = tpl["citation_tag"][lang]
        for idx, row in enumerate(rows[:limit]):
            doc_id = f"{prefix}-{row.get('title', idx)}"
            gold_ctx = str(row["context"])[:950]
            answer_text = str(row["answers"]["text"][0]).strip()
            distractors = _sample_distractors(pool, str(row.get("title", "")), rng.randint(1, 2), rng)
            gold_chunk = {"source_name": f"{doc_id}.txt", "content_raw": gold_ctx, "page_number": 1}
            chunks = distractors + [gold_chunk]
            rng.shuffle(chunks)
            gold_idx = chunks.index(gold_chunk) + 1
            cite = tag_tpl.format(index=gold_idx)
            ref = f"{answer_text} {cite}."
            examples.append(
                RagExample(
                    example_id=f"{slice_name}-{idx:05d}",
                    source_doc_id=doc_id,
                    slice_name=slice_name,  # type: ignore[arg-type]
                    language=lang,
                    query=str(row["question"]).strip(),
                    chunks=chunks,
                    reference_answer=ref,
                    expected_citations=[gold_idx],
                    is_unanswerable=False,
                    thinking=(idx % 8 == 0),  # ~12.5% /think replay per spec
                )
            )

    _add_answerable(vi_ans, n_vi, "vi_qa", "vi", vi_pool, "vi")
    _add_answerable(en_ans, n_en, "en_qa", "en", en_pool, "en")

    # Cross-lingual slice: keep query in target language while mixing distractor/context language
    # (deterministic pairing from open QA rows when parallel translation isn't present)
    n_cross_vi = n_cross // 2
    _add_answerable(vi_ans[n_vi : n_vi + n_cross_vi], n_cross_vi, "cross_lingual", "vi", en_pool, "xvi")
    _add_answerable(en_ans[n_en : n_en + (n_cross - n_cross_vi)], n_cross - n_cross_vi, "cross_lingual", "en", vi_pool, "xen")

    # Abstention slice (both VI and EN unanswerable questions)
    abst_vi = vi_unans[: int(n_abst * 0.7)]
    abst_en = en_unans[: n_abst - len(abst_vi)]
    for idx, row in enumerate(abst_vi):
        doc_id = f"vi-unans-{row.get('title', idx)}"
        chunks = [{"source_name": f"{doc_id}.txt", "content_raw": str(row["context"])[:950], "page_number": 1}]
        chunks.extend(_sample_distractors(vi_pool, str(row.get("title", "")), 1, rng))
        examples.append(
            RagExample(
                example_id=f"abst-vi-{idx:05d}",
                source_doc_id=doc_id,
                slice_name="abstention",
                language="vi",
                query=str(row["question"]).strip(),
                chunks=chunks,
                reference_answer=tpl["abstention_phrase"]["vi"],
                expected_citations=[],
                is_unanswerable=True,
                thinking=False,
            )
        )
    for idx, row in enumerate(abst_en):
        doc_id = f"en-unans-{row.get('title', idx)}"
        chunks = [{"source_name": f"{doc_id}.txt", "content_raw": str(row["context"])[:950], "page_number": 1}]
        chunks.extend(_sample_distractors(en_pool, str(row.get("title", "")), 1, rng))
        examples.append(
            RagExample(
                example_id=f"abst-en-{idx:05d}",
                source_doc_id=doc_id,
                slice_name="abstention",
                language="en",
                query=str(row["question"]).strip(),
                chunks=chunks,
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
    """Download open HF QA datasets (100% free) and build the versioned SFT snapshot."""
    from datasets import load_dataset  # Lazy import so CPU unit tests avoid network/import overhead

    vi_ds = load_dataset(vi_dataset, split="train")
    en_ds = load_dataset(en_dataset, split="train")
    vi_rows = list(vi_ds.select(range(min(len(vi_ds), target_size * 3))))
    en_rows = list(en_ds.select(range(min(len(en_ds), target_size * 3))))

    examples = _assemble_from_qa_rows(vi_rows, en_rows, target_size=target_size, seed=seed)
    return build_sft_dataset(examples, output_dir=output_dir, seed=seed)
