from pathlib import Path

import pytest

from localmind_ml.data.builder import (
    build_sft_dataset,
    detect_pii,
    group_split_by_doc_id,
)
from localmind_ml.data.schema import RagExample


def _make_example(
    idx: int,
    doc_id: str,
    slice_name: str = "vi_qa",
    text: str = "Nội dung an toàn",
) -> RagExample:
    return RagExample(
        example_id=f"ex-{idx}",
        source_doc_id=doc_id,
        slice_name=slice_name,  # type: ignore[arg-type]
        language="en" if slice_name == "en_qa" else "vi",
        query="Câu hỏi mẫu?",
        chunks=[{"source_name": f"{doc_id}.md", "content_raw": text, "page_number": 1}],
        reference_answer=(
            "Câu trả lời mẫu [Nguồn #1]."
            if slice_name != "abstention"
            else "Tài liệu không chứa đủ thông tin để trả lời câu hỏi này."
        ),
        expected_citations=[1] if slice_name != "abstention" else [],
        is_unanswerable=(slice_name == "abstention"),
    )


def test_group_split_guarantees_zero_doc_id_leakage():
    examples = [_make_example(i, f"doc-{i // 3}") for i in range(60)]
    splits = group_split_by_doc_id(examples, seed=42)
    train_docs = {e.source_doc_id for e in splits["train"]}
    val_docs = {e.source_doc_id for e in splits["val"]}
    test_docs = {e.source_doc_id for e in splits["test"]}
    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 60


def test_detect_pii_flags_email_vn_phone_and_cccd():
    hits = detect_pii("Liên hệ hoa@example.com hoặc 0912345678, CCCD 079123456789.")
    assert "email" in hits
    assert "phone" in hits
    assert "cccd" in hits
    assert detect_pii("Hợp đồng bảo hành thiết bị trong 24 tháng.") == []


def test_build_sft_dataset_deterministic_snapshot_and_scrubs_pii(tmp_path: Path):
    examples = [_make_example(i, f"doc-{i}") for i in range(20)]
    examples.append(_make_example(99, "doc-pii", text="Email: leak@test.vn"))
    m1 = build_sft_dataset(examples, tmp_path / "run1", seed=42)
    m2 = build_sft_dataset(examples, tmp_path / "run2", seed=42)
    assert m1["pii_dropped"] == 1
    assert m1["total_examples"] == 20
    assert m1["snapshot_sha256"] == m2["snapshot_sha256"]
    assert (tmp_path / "run1" / "train.jsonl").exists()
    assert (tmp_path / "run1" / "val.jsonl").exists()
    assert (tmp_path / "run1" / "test.jsonl").exists()
    assert (tmp_path / "run1" / "dataset_manifest.json").exists()


def test_assemble_from_qa_rows_has_no_cross_split_leakage_or_filename_shortcuts():
    from localmind_ml.data.builder import _assemble_from_qa_rows, build_sft_dataset

    vi_rows = []
    en_rows = []
    for i in range(12):
        # Same article title has both answerable and unanswerable rows
        vi_rows.append(
            {
                "title": f"ArtVI_{i}",
                "context": ("Đoạn mở đầu dài. " * 70) + "Đáp án đúng ở cuối đoạn văn.",
                "question": f"Câu hỏi Việt {i}?",
                "answers": {"text": ["Đáp án đúng"], "answer_start": [len("Đoạn mở đầu dài. " * 70)]},
            }
        )
        vi_rows.append(
            {
                "title": f"ArtVI_{i}",
                "context": "Nội dung bài viết Việt không chứa đáp án.",
                "question": f"Câu hỏi không trả lời được {i}?",
                "answers": {"text": [], "answer_start": []},
            }
        )
        en_rows.append(
            {
                "title": f"ArtEN_{i}",
                "context": f"English article body {i} with clear answer fact.",
                "question": f"English question {i}?",
                "answers": {"text": ["clear answer fact"], "answer_start": [26]},
            }
        )
        en_rows.append(
            {
                "title": f"ArtEN_{i}",
                "context": f"English article body {i} without answer.",
                "question": f"Unanswerable English {i}?",
                "answers": {"text": [], "answer_start": []},
            }
        )

    examples = _assemble_from_qa_rows(vi_rows, en_rows, target_size=24, seed=42)
    splits = group_split_by_doc_id(examples, seed=42)
    train_docs = {e.source_doc_id for e in splits["train"]}
    val_docs = {e.source_doc_id for e in splits["val"]}
    test_docs = {e.source_doc_id for e in splits["test"]}
    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)
    for ex in examples:
        # No slice/label prefix shortcuts in source_name
        for ch in ex.chunks:
            assert not ch["source_name"].startswith(("vi-unans-", "en-unans-", "xvi-", "xen-", "vi-", "en-"))
        # Answerable examples never lose gold answer from truncation & stay /no_think without CoT
        if not ex.is_unanswerable:
            gold_chunk = ex.chunks[ex.expected_citations[0] - 1]["content_raw"]
            ans_core = ex.reference_answer.split("[")[0].strip()
            assert ans_core in gold_chunk
            assert ex.thinking is False


def test_build_sft_dataset_isolates_distractors_within_each_split(tmp_path: Path):
    import json

    from localmind_ml.data.builder import attach_in_split_distractors

    examples = [_make_example(i, f"doc-{i}", text=f"UNIQUE_BODY_{i}") for i in range(20)]
    splits = group_split_by_doc_id(examples, seed=42)
    isolated = attach_in_split_distractors(splits, distractors_per_example=1, seed=42)

    test_bodies = {
        ch["content_raw"]
        for ex in isolated["test"]
        for ch in ex.chunks
        if ch["content_raw"].startswith("UNIQUE_BODY_")
        and int(ch["content_raw"].split("_")[-1]) in {int(e.source_doc_id.split("-")[-1]) for e in splits["test"]}
    }
    for ex in isolated["train"]:
        for ch in ex.chunks:
            assert ch["content_raw"] not in test_bodies

    # Also ensure build_sft_dataset writes clean splits
    m = build_sft_dataset(examples, tmp_path / "iso", seed=42)
    assert m["total_examples"] == 20
    loaded_train = [json.loads(line) for line in (tmp_path / "iso" / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(loaded_train) == m["split_counts"]["train"]


def test_augment_training_abstentions_excludes_val_and_test_doc_ids():
    from localmind_ml.data.builder import augment_training_abstentions

    train = [_make_example(0, "vi:TrainDoc0", text="Nội dung train 0."), _make_example(1, "en:TrainDoc1", slice_name="en_qa", text="English train 1.")]
    val = [_make_example(2, "vi:ValDoc", text="Nội dung val.")]
    test = [_make_example(3, "en:TestDoc", slice_name="en_qa", text="English test.")]

    vi_unans = [
        {"title": "ValDoc", "context": "Leak val.", "question": "Q leak val?", "answers": {"text": [], "answer_start": []}},
        {"title": "FreshVI", "context": "Đoạn văn mới không chứa đáp án.", "question": "Q fresh vi?", "answers": {"text": [], "answer_start": []}},
        {"title": "PiiVI", "context": "Liên hệ leak@example.com để biết.", "question": "Q pii vi?", "answers": {"text": [], "answer_start": []}},
    ]
    en_unans = [
        {"title": "TestDoc", "context": "Leak test.", "question": "Q leak test?", "answers": {"text": [], "answer_start": []}},
        {"title": "FreshEN", "context": "New English excerpt without answer.", "question": "Q fresh en?", "answers": {"text": [], "answer_start": []}},
    ]

    augmented, added_stats = augment_training_abstentions(
        train_examples=train,
        val_examples=val,
        test_examples=test,
        vi_unanswerable_rows=vi_unans,
        en_unanswerable_rows=en_unans,
        add_vi=5,
        add_en=5,
        seed=42,
    )
    forbidden = {e.source_doc_id for e in val + test}
    aug_docs = {e.source_doc_id for e in augmented}
    assert aug_docs.isdisjoint(forbidden)
    assert added_stats["vi_added"] == 1
    assert added_stats["en_added"] == 1
    assert added_stats["pii_dropped"] == 1
    new_rows = augmented[len(train):]
    for ex in new_rows:
        assert ex.is_unanswerable is True
        assert ex.slice_name == "abstention"
        assert ex.expected_citations == []
        assert len(ex.chunks) >= 2
        for ch in ex.chunks:
            assert ch["source_name"].startswith("doc_")



