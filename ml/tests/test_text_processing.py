import unicodedata
from pathlib import Path

from localmind_ml.contracts import load_golden_fixtures
from localmind_ml.text_processing import chunk_document, normalize_vietnamese

SHARED_DIR = Path(__file__).resolve().parents[2] / "shared"


def test_normalize_vietnamese_handles_d_stroke_and_nfc_nfd_parity():
    nfc = unicodedata.normalize("NFC", "Đồng Nai — Điện thoại OPPO Find X9 Đẹp!")
    nfd = unicodedata.normalize("NFD", "Đồng Nai — Điện thoại OPPO Find X9 Đẹp!")
    assert normalize_vietnamese(nfc) == "dong nai — dien thoai oppo find x9 dep!"
    assert normalize_vietnamese(nfc) == normalize_vietnamese(nfd)


def test_normalize_vietnamese_matches_golden_fixtures():
    fixtures = load_golden_fixtures(SHARED_DIR)
    for case in fixtures["normalization_cases"]:
        assert normalize_vietnamese(case["input"]) == case["expected"]


def test_chunk_document_respects_size_and_overlap():
    text = "\n\n".join([f"Đoạn số {i}: " + ("nội dung mẫu " * 25) for i in range(6)])
    chunks = chunk_document(
        text, source_name="hop_dong.pdf", document_id="doc-1", page_number=4, shared_dir=SHARED_DIR
    )
    assert len(chunks) >= 2
    assert all(len(c.content_raw) <= 1000 for c in chunks)
    assert all(c.page_number == 4 and c.source_name == "hop_dong.pdf" for c in chunks)
    assert chunks[0].content_raw[-80:].strip() in chunks[1].content_raw


def test_chunk_document_handles_short_and_long_unbroken_text():
    empty_chunks = chunk_document("   \n\n  ", source_name="empty.txt", document_id="d0", shared_dir=SHARED_DIR)
    assert empty_chunks == []

    long_word = "a" * 2500
    chunks = chunk_document(long_word, source_name="blob.txt", document_id="d1", shared_dir=SHARED_DIR)
    assert len(chunks) >= 3
    assert all(len(c.content_raw) <= 1000 for c in chunks)


def test_chunk_document_matches_golden_fixtures():
    fixtures = load_golden_fixtures(SHARED_DIR)
    for case in fixtures["chunking_cases"]:
        chunks = chunk_document(
            case["text"],
            source_name=case["source_name"],
            document_id=case["document_id"],
            page_number=case.get("page_number"),
            heading_path=case.get("heading_path"),
            shared_dir=SHARED_DIR,
        )
        assert len(chunks) == case["expected_chunk_count"]
        assert case["must_contain"] in chunks[0].content_raw


def test_chunk_document_normalizes_nfd_input_to_nfc_before_sizing():
    nfc_text = ("Tiếng Việt có dấu rất dài. " * 35).strip()
    nfd_text = unicodedata.normalize("NFD", nfc_text)
    chunks_nfc = chunk_document(nfc_text, "a.pdf", "d1", shared_dir=SHARED_DIR)
    chunks_nfd = chunk_document(nfd_text, "a.pdf", "d1", shared_dir=SHARED_DIR)
    assert len(chunks_nfc) == len(chunks_nfd)
    assert chunks_nfc[0].content_raw == chunks_nfd[0].content_raw
    assert unicodedata.is_normalized("NFC", chunks_nfd[0].content_raw)

