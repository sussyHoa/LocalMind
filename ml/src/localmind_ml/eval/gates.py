"""Fail-closed promotion gates comparing candidate fine-tuned model vs base baseline."""

from __future__ import annotations

import math
from dataclasses import dataclass

from localmind_ml.eval.metrics import EvalSummary

REQUIRED_OVERALL_METRICS = (
    "citation_format_valid",
    "abstention_accuracy",
    "language_compliance",
    "answer_faithfulness_f1",
)


@dataclass(frozen=True)
class GateReport:
    """Result of evaluating all fail-closed promotion gates."""

    passed: bool
    failures: list[str]


def _is_finite(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def check_promotion_gates(candidate: EvalSummary, baseline: EvalSummary) -> GateReport:
    """Apply spec Section 8.3 fail-closed promotion criteria (rejects NaN and <=0 perf inputs)."""
    failures: list[str] = []
    valid_overall: set[str] = set()

    for metric_name in REQUIRED_OVERALL_METRICS:
        if metric_name not in candidate.overall or metric_name not in baseline.overall:
            failures.append(f"Missing required metric: {metric_name}")
        elif not _is_finite(candidate.overall[metric_name]) or not _is_finite(baseline.overall[metric_name]):
            failures.append(f"Non-finite metric value for {metric_name}")
        else:
            valid_overall.add(metric_name)

    if "citation_format_valid" in valid_overall:
        cand_cit = candidate.overall["citation_format_valid"]
        base_cit = baseline.overall["citation_format_valid"]
        if not (cand_cit >= 0.90 or (cand_cit - base_cit) >= 0.15):
            failures.append(
                f"citation_format_valid={cand_cit:.4f} failed (need >=0.90 or >=+0.15 over base {base_cit:.4f})"
            )

    if "abstention_accuracy" in valid_overall:
        cand_abst = candidate.overall["abstention_accuracy"]
        base_abst = baseline.overall["abstention_accuracy"]
        if not (cand_abst >= 0.85 and cand_abst >= base_abst):
            failures.append(
                f"abstention_accuracy={cand_abst:.4f} failed (need >=0.85 and >= base {base_abst:.4f})"
            )

    if "language_compliance" in valid_overall:
        cand_lang = candidate.overall["language_compliance"]
        if not (cand_lang >= 0.95):
            failures.append(f"language_compliance={cand_lang:.4f} failed (need >=0.95)")

    for slice_name, base_metrics in sorted(baseline.by_slice.items()):
        if "answer_faithfulness_f1" not in base_metrics:
            continue
        cand_slice = candidate.by_slice.get(slice_name, {})
        if "answer_faithfulness_f1" not in cand_slice:
            failures.append(f"Missing slice metric: {slice_name}.answer_faithfulness_f1")
            continue
        cand_val = cand_slice["answer_faithfulness_f1"]
        base_val = base_metrics["answer_faithfulness_f1"]
        if not (_is_finite(cand_val) and _is_finite(base_val)):
            failures.append(f"Non-finite slice metric: {slice_name}.answer_faithfulness_f1")
            continue
        diff = cand_val - base_val
        if not (diff >= -0.01):
            failures.append(
                f"Slice regression on {slice_name}: {cand_val:.4f} vs base {base_val:.4f} ({diff:+.4f} < -0.01)"
            )

    if not (
        _is_finite(baseline.artifact_size_mb)
        and _is_finite(candidate.artifact_size_mb)
        and baseline.artifact_size_mb > 0
        and candidate.artifact_size_mb > 0
    ):
        failures.append(
            f"Invalid artifact_size_mb (must be >0): candidate={candidate.artifact_size_mb}, baseline={baseline.artifact_size_mb}"
        )
    else:
        size_ratio = abs(candidate.artifact_size_mb - baseline.artifact_size_mb) / baseline.artifact_size_mb
        if not (size_ratio <= 0.05):
            failures.append(
                f"artifact_size_mb drift {size_ratio * 100:.2f}% exceeds ±5% ({candidate.artifact_size_mb:.1f} vs {baseline.artifact_size_mb:.1f})"
            )

    if not (
        _is_finite(baseline.eval_decode_tps)
        and _is_finite(candidate.eval_decode_tps)
        and baseline.eval_decode_tps > 0
        and candidate.eval_decode_tps > 0
    ):
        failures.append(
            f"Invalid eval_decode_tps (must be >0): candidate={candidate.eval_decode_tps}, baseline={baseline.eval_decode_tps}"
        )
    else:
        tps_ratio = abs(candidate.eval_decode_tps - baseline.eval_decode_tps) / baseline.eval_decode_tps
        if not (tps_ratio <= 0.05):
            failures.append(
                f"eval_decode_tps drift {tps_ratio * 100:.2f}% exceeds ±5% ({candidate.eval_decode_tps:.2f} vs {baseline.eval_decode_tps:.2f})"
            )

    return GateReport(passed=len(failures) == 0, failures=failures)
