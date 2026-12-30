from pathlib import Path

from localmind_ml.contracts import load_golden_fixtures
from localmind_ml.prompts import build_rag_messages
from localmind_ml.text_processing import Chunk

SHARED_DIR = Path(__file__).resolve().parents[2] / "shared"


def test_build_rag_messages_vi_no_think_formats_citations():
    chunks = [Chunk("c1", "d1", "hop_dong.pdf", 0, "Bảo hành 24 tháng.", "bao hanh 24 thang.", page_number=4)]
    msgs = build_rag_messages("Thời hạn bảo hành?", chunks, language="vi", thinking=False, shared_dir=SHARED_DIR)
    assert msgs[0]["role"] == "system"
    assert "[Nguồn #1 | hop_dong.pdf | trang 4]" in msgs[1]["content"]
    assert "/no_think" in msgs[1]["content"]


def test_build_rag_messages_en_think_on_clips_context_budget():
    chunks = [Chunk(f"c{i}", "d1", "spec.md", i, "A" * 900, "a" * 900) for i in range(6)]
    msgs = build_rag_messages(
        "Summary?", chunks, language="en", thinking=True, max_context_chars=2000, shared_dir=SHARED_DIR
    )
    assert "[Source #1 | spec.md]" in msgs[1]["content"]
    assert "[Source #4" not in msgs[1]["content"]
    assert "/think" in msgs[1]["content"]


def test_build_rag_messages_matches_golden_fixtures():
    fixtures = load_golden_fixtures(SHARED_DIR)
    for case in fixtures["prompt_cases"]:
        chunks = [
            Chunk(
                chunk_id=f"c{i}",
                document_id="d1",
                source_name=ch["source_name"],
                chunk_index=i,
                content_raw=ch["content_raw"],
                content_normalized=ch["content_raw"].lower(),
                page_number=ch.get("page_number"),
                heading_path=ch.get("heading_path"),
            )
            for i, ch in enumerate(case["chunks"])
        ]
        msgs = build_rag_messages(
            case["query"],
            chunks,
            language=case["language"],
            thinking=case["thinking"],
            shared_dir=SHARED_DIR,
        )
        assert case["expected_header"] in msgs[1]["content"]
        assert case["expected_think_control"] in msgs[1]["content"]


def test_build_rag_messages_auto_detects_english_query():
    chunks = [Chunk("c1", "d1", "guide.md", 0, "Battery lasts 18 hours.", "battery lasts 18 hours.")]
    msgs = build_rag_messages("How long does the battery last on one charge?", chunks, language="auto", shared_dir=SHARED_DIR)
    assert "[Source #1 | guide.md]" in msgs[1]["content"]

