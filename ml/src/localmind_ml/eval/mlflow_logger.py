"""Local SQLite MLflow logging helper for LocalMind experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow

from localmind_ml.eval.gates import GateReport
from localmind_ml.eval.metrics import EvalSummary


def log_eval_to_mlflow(
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    summary: EvalSummary,
    gate_report: GateReport | None = None,
    artifacts: list[Path] | None = None,
) -> str:
    """Log params, overall/slice metrics, gate result, and optional artifacts to MLflow."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metric("artifact_size_mb", summary.artifact_size_mb)
        mlflow.log_metric("eval_decode_tps", summary.eval_decode_tps)
        for key, value in summary.overall.items():
            mlflow.log_metric(f"overall_{key}", value)
        for slice_name, slice_metrics in summary.by_slice.items():
            for key, value in slice_metrics.items():
                mlflow.log_metric(f"slice_{slice_name}_{key}", value)
        if gate_report is not None:
            mlflow.set_tag("promotion_gate_passed", str(gate_report.passed).lower())
            if gate_report.failures:
                mlflow.log_text("\n".join(gate_report.failures), "gate_failures.txt")
        if artifacts:
            for artifact_path in artifacts:
                if artifact_path.exists():
                    mlflow.log_artifact(str(artifact_path))
        return run.info.run_id
