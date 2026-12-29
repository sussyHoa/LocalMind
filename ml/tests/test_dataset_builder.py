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
