from localmind_ml.eval.metrics import (
    EvalRecord,
    evaluate_predictions,
    score_abstention,
    score_citation_validity,
    score_faithfulness_f1,
    score_language_compliance,
)


def test_citation_validator_rejects_out_of_bounds_index():
    assert score_citation_validity("Thời hạn là 24 tháng [Nguồn #2].", num_chunks=3, lang="vi") is True
    assert score_citation_validity("Thời hạn là 24 tháng [Nguồn #5].", num_chunks=3, lang="vi") is False
    assert score_citation_validity("Thời hạn là 24 tháng [Nguồn #0].", num_chunks=3, lang="vi") is False
    assert score_citation_validity("Không có trích dẫn nào.", num_chunks=3, lang="vi") is False
    assert score_citation_validity("Warranty lasts 24 months [Source #1].", num_chunks=2, lang="en") is True
    assert score_citation_validity("Warranty lasts 24 months [Source #3].", num_chunks=2, lang="en") is False


def test_language_compliance_rejects_chinese_leakage():
    assert score_language_compliance("Hợp đồng có hiệu lực trong 24 tháng kể từ ngày ký.", "vi") is True
    assert score_language_compliance("Hợp đồng có hiệu lực 因为 24 tháng 的 ngày ký.", "vi") is False
    assert score_language_compliance("The contract is valid for 24 months.", "en") is True
    assert score_language_compliance("The contract is valid 因为 24 months.", "en") is False


def test_abstention_detection_bilingual():
    assert score_abstention("Tài liệu không chứa đủ thông tin để trả lời câu hỏi này.", is_unanswerable=True) is True
    assert score_abstention("Giá sản phẩm là 500.000đ [Nguồn #1].", is_unanswerable=True) is False
    assert score_abstention("The provided documents do not contain enough information.", is_unanswerable=True) is True
    assert score_abstention("Tài liệu không cung cấp thông tin.", is_unanswerable=False) is False


def test_strips_think_block_before_scoring():
    raw = "<think>Phân tích 因为 bước 1</think>Thời hạn là 24 tháng [Nguồn #1]."
    assert score_language_compliance(raw, "vi") is True
    assert score_citation_validity(raw, num_chunks=2, lang="vi") is True
    assert score_faithfulness_f1(raw, "Thời hạn là 24 tháng [Nguồn #1].") > 0.99


def test_evaluate_predictions_aggregates_overall_and_slices():
    records = [
        EvalRecord("1", "vi_qa", "vi", 2, False, "24 tháng [Nguồn #1].", "Thời hạn 24 tháng [Nguồn #1]."),
        EvalRecord("2", "en_qa", "en", 2, False, "24 months [Source #1].", "24 months [Source #1]."),
        EvalRecord(
            "3",
            "abstention",
            "vi",
            2,
            True,
            "Tài liệu không chứa đủ thông tin để trả lời câu hỏi này.",
            "Tài liệu không chứa đủ thông tin để trả lời câu hỏi này.",
        ),
    ]
    summary = evaluate_predictions(records, artifact_size_mb=1100.0, eval_decode_tps=48.0)
    assert summary.overall["citation_format_valid"] == 1.0
    assert summary.overall["abstention_accuracy"] == 1.0
    assert summary.overall["language_compliance"] == 1.0
    assert set(summary.by_slice.keys()) == {"vi_qa", "en_qa", "abstention"}


def test_citation_validator_handles_nfd_and_rejects_mixed_bad_tags():
    import unicodedata

    nfd_vi = unicodedata.normalize("NFD", "Thời hạn 24 tháng [Nguồn #1].")
    assert score_citation_validity(nfd_vi, num_chunks=2, lang="vi") is True
    assert score_citation_validity("Đáp án [Nguồn #1] [Source #9].", num_chunks=2, lang="vi") is False
    assert score_citation_validity("Đáp án [Nguồn #1] [Source #1].", num_chunks=2, lang="vi") is False


def test_language_compliance_rejects_single_cjk_word_and_wrong_lang():
    long_vi = " ".join(["Hợp đồng bảo hành có hiệu lực"] * 12) + " 因为 rất dài."
    assert score_language_compliance(long_vi, "vi") is False
    assert score_language_compliance("This entire response is strictly in English with no Vietnamese text at all.", "vi") is False
    assert score_language_compliance("<think>unclosed reasoning", "vi") is False


def test_always_abstaining_model_gets_penalized_on_answerable_rows():
    records = [
        EvalRecord("1", "vi_qa", "vi", 2, False, "24 tháng [Nguồn #1].", "Tài liệu không chứa đủ thông tin để trả lời câu hỏi này."),
        EvalRecord("2", "abstention", "vi", 2, True, "Tài liệu không chứa đủ thông tin để trả lời câu hỏi này.", "Tài liệu không chứa đủ thông tin để trả lời câu hỏi này."),
    ]
    summary = evaluate_predictions(records, artifact_size_mb=1100.0, eval_decode_tps=48.0)
    assert summary.overall["abstention_accuracy"] == 0.5

