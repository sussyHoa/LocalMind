from pathlib import Path

from localmind_ml.eval.gates import check_promotion_gates
from localmind_ml.eval.metrics import EvalSummary
from localmind_ml.eval.mlflow_logger import log_eval_to_mlflow


def _summary(
    cit: float,
    abst: float,
    lang: float,
    f1_vi: float,
    f1_en: float,
    size: float = 1100.0,
    tps: float = 45.0,
) -> EvalSummary:
    return EvalSummary(
        overall={
            "citation_format_valid": cit,
            "abstention_accuracy": abst,
            "language_compliance": lang,
            "answer_faithfulness_f1": (f1_vi + f1_en) / 2,
        },
        by_slice={
            "vi_qa": {"answer_faithfulness_f1": f1_vi},
            "en_qa": {"answer_faithfulness_f1": f1_en},
        },
        artifact_size_mb=size,
        eval_decode_tps=tps,
    )


def test_promotion_gate_passes_valid_improvement_and_fails_slice_regression():
    base = _summary(0.65, 0.72, 0.94, 0.62, 0.68)
    good = _summary(0.92, 0.88, 0.98, 0.71, 0.68)
    bad_en = _summary(0.92, 0.88, 0.98, 0.75, 0.60)
    assert check_promotion_gates(good, base).passed is True
    report = check_promotion_gates(bad_en, base)
    assert report.passed is False
    assert any("en_qa" in f for f in report.failures)


def test_promotion_gate_fails_closed_on_size_or_tps_drift_and_missing_metric():
    base = _summary(0.65, 0.72, 0.94, 0.62, 0.68)
    too_big = _summary(0.92, 0.88, 0.98, 0.71, 0.68, size=1250.0)
    too_slow = _summary(0.92, 0.88, 0.98, 0.71, 0.68, tps=38.0)
    missing = EvalSummary(overall={}, by_slice={}, artifact_size_mb=1100.0, eval_decode_tps=45.0)
    assert check_promotion_gates(too_big, base).passed is False
    assert check_promotion_gates(too_slow, base).passed is False
    assert check_promotion_gates(missing, base).passed is False


def test_promotion_gate_accepts_citation_gain_of_15pp_even_below_90():
    base = _summary(0.65, 0.72, 0.94, 0.62, 0.68)
    improved = _summary(0.82, 0.86, 0.96, 0.68, 0.68)
    assert check_promotion_gates(improved, base).passed is True


def test_mlflow_logger_writes_sqlite_run(tmp_path: Path):
    db_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    run_id = log_eval_to_mlflow(
        tracking_uri=db_uri,
        experiment_name="localmind-eval",
        run_name="test-run",
        params={"model": "qwen3-1.7b"},
        summary=_summary(0.92, 0.88, 0.98, 0.71, 0.68),
    )
    assert len(run_id) > 10


def test_promotion_gate_fails_closed_on_nan_and_zero_baseline_size_or_tps():
    base = _summary(0.65, 0.72, 0.94, 0.62, 0.68, size=0.0, tps=0.0)
    cand = _summary(0.92, 0.88, float("nan"), 0.71, 0.68, size=1100.0, tps=45.0)
    report = check_promotion_gates(cand, base)
    assert report.passed is False
    assert any("language_compliance" in f for f in report.failures)
    assert any("artifact_size_mb" in f for f in report.failures)
    assert any("eval_decode_tps" in f for f in report.failures)

