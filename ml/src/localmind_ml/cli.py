"""Unified CLI entrypoint for LocalMind ML pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from localmind_ml.data.builder import fetch_and_assemble_free_dataset
from localmind_ml.data.schema import RagExample
from localmind_ml.eval.gates import check_promotion_gates
from localmind_ml.eval.metrics import EvalRecord, EvalSummary, evaluate_predictions
from localmind_ml.eval.mlflow_logger import log_eval_to_mlflow
from localmind_ml.export.gguf import compute_sha256, merge_and_export_gguf
from localmind_ml.export.manifest import upsert_manifest_entry
from localmind_ml.prompts import build_rag_messages
from localmind_ml.text_processing import Chunk, normalize_vietnamese
from localmind_ml.training.config import load_train_config
from localmind_ml.training.train_qlora import run_qlora_training


def _load_eval_summary(path: Path) -> EvalSummary:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return EvalSummary(
        overall=dict(raw.get("overall", {})),
        by_slice={k: dict(v) for k, v in raw.get("by_slice", {}).items()},
        artifact_size_mb=float(raw.get("artifact_size_mb", 0.0)),
        eval_decode_tps=float(raw.get("eval_decode_tps", 0.0)),
    )


def _save_eval_summary(summary: EvalSummary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "overall": summary.overall,
                "by_slice": summary.by_slice,
                "artifact_size_mb": summary.artifact_size_mb,
                "eval_decode_tps": summary.eval_decode_tps,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def build_llama_cli_command(
    llama_cli: Path,
    gguf: Path,
    prompt_file: Path,
    n_predict: int,
    n_ctx: int,
) -> list[str]:
    """Build non-interactive single-turn llama-cli command reading UTF-8 prompt from file."""
    return [
        str(llama_cli),
        "-m",
        str(gguf),
        "-f",
        str(prompt_file),
        "-n",
        str(n_predict),
        "-c",
        str(n_ctx),
        "--temp",
        "0.0",
        "--single-turn",
        "--no-display-prompt",
    ]


def _run_llama_completion(llama_cli: Path, gguf: Path, prompt: str, n_predict: int, n_ctx: int) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tf:
        tf.write(prompt)
        prompt_path = Path(tf.name)
    try:
        cmd = build_llama_cli_command(llama_cli, gguf, prompt_path, n_predict, n_ctx)
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        return proc.stdout.strip()
    finally:
        prompt_path.unlink(missing_ok=True)


def _run_llama_bench_tps(llama_bench: Path, gguf: Path) -> float:
    """Measure steady-state decode tok/s via llama-bench (not cold model-load time)."""
    proc = subprocess.run(
        [str(llama_bench), "-m", str(gguf), "-p", "256", "-n", "128", "-o", "json"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    rows = json.loads(proc.stdout)
    for row in rows:
        if row.get("n_gen", 0) > 0:
            return float(row["avg_ts"])
    return 0.0


def _cmd_build_data(args: argparse.Namespace) -> int:
    manifest = fetch_and_assemble_free_dataset(
        output_dir=Path(args.output_dir),
        target_size=args.target_size,
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _cmd_train_qlora(args: argparse.Namespace) -> int:
    cfg = load_train_config(Path(args.config))
    result = run_qlora_training(cfg, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_export_gguf(args: argparse.Namespace) -> int:
    result = merge_and_export_gguf(
        base_model_id=args.base_model,
        adapter_dir=Path(args.adapter_dir),
        output_dir=Path(args.output_dir),
        llama_cpp_dir=Path(args.llama_cpp_dir),
        quant_type=args.quant_type,
        output_name=args.output_name,
    )
    if args.manifest_path:
        entry: dict[str, Any] = {
            "model_id": args.output_name,
            "display_name": args.output_name,
            "role": "llm",
            "tier": 2,
            "quantization": args.quant_type,
            "size_bytes": result["size_bytes"],
            "sha256": result["sha256"],
            "min_ram_mb": 6144,
            "default_ctx": 4096,
            "prompt_template_version": "1.0",
            "download_url": args.download_url,
            "base_model_id": args.base_model,
        }
        upsert_manifest_entry(Path(args.manifest_path), entry)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval_gguf(args: argparse.Namespace) -> int:
    gguf_path = Path(args.gguf)
    test_path = Path(args.test_jsonl)
    size_mb = gguf_path.stat().st_size / (1024 * 1024)
    sha256 = compute_sha256(gguf_path)

    records: list[EvalRecord] = []
    if args.override_tps is not None:
        decode_tps = float(args.override_tps)
    elif args.llama_bench:
        decode_tps = _run_llama_bench_tps(Path(args.llama_bench), gguf_path)
    else:
        decode_tps = 0.0

    if args.predictions_jsonl:
        preds: dict[str, str] = {}
        for line in Path(args.predictions_jsonl).read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                preds[obj["example_id"]] = obj["predicted_answer"]
        for line in test_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ex = RagExample.model_validate_json(line)
            records.append(
                EvalRecord(
                    example_id=ex.example_id,
                    slice_name=ex.slice_name,
                    target_lang=ex.language,
                    num_chunks=len(ex.chunks),
                    is_unanswerable=ex.is_unanswerable,
                    reference_answer=ex.reference_answer,
                    predicted_answer=preds.get(ex.example_id, ""),
                )
            )
    else:
        llama_cli = Path(args.llama_cli)
        lines = [ln for ln in test_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if args.max_samples:
            lines = lines[: args.max_samples]
        for line in lines:
            ex = RagExample.model_validate_json(line)
            chunks = [
                Chunk(
                    chunk_id=f"{ex.example_id}-c{i}",
                    document_id=ex.source_doc_id,
                    source_name=str(ch.get("source_name", f"{ex.source_doc_id}.txt")),
                    chunk_index=i,
                    content_raw=str(ch.get("content_raw", "")),
                    content_normalized=normalize_vietnamese(str(ch.get("content_raw", ""))),
                    page_number=ch.get("page_number"),
                    heading_path=ch.get("heading_path"),
                )
                for i, ch in enumerate(ex.chunks)
            ]
            msgs = build_rag_messages(ex.query, chunks, language=ex.language, thinking=False)
            prompt = (
                f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n"
                f"<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            pred = _run_llama_completion(llama_cli, gguf_path, prompt, n_predict=args.n_predict, n_ctx=args.n_ctx)
            records.append(
                EvalRecord(
                    example_id=ex.example_id,
                    slice_name=ex.slice_name,
                    target_lang=ex.language,
                    num_chunks=len(ex.chunks),
                    is_unanswerable=ex.is_unanswerable,
                    reference_answer=ex.reference_answer,
                    predicted_answer=pred,
                )
            )

    summary = evaluate_predictions(records, artifact_size_mb=size_mb, eval_decode_tps=decode_tps)
    if args.output_json:
        _save_eval_summary(summary, Path(args.output_json))

    run_id = log_eval_to_mlflow(
        tracking_uri=args.mlflow_uri,
        experiment_name=args.experiment,
        run_name=args.run_name,
        params={"gguf": str(gguf_path), "sha256": sha256, "num_records": len(records)},
        summary=summary,
        artifacts=[Path(args.output_json)] if args.output_json else None,
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "overall": summary.overall,
                "by_slice": summary.by_slice,
                "artifact_size_mb": summary.artifact_size_mb,
                "eval_decode_tps": summary.eval_decode_tps,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_check_gate(args: argparse.Namespace) -> int:
    baseline = _load_eval_summary(Path(args.baseline_json))
    candidate = _load_eval_summary(Path(args.candidate_json))
    report = check_promotion_gates(candidate=candidate, baseline=baseline)
    if report.passed:
        print("PROMOTION GATE: PASSED")
        return 0
    print("PROMOTION GATE: FAILED")
    for failure in report.failures:
        print(f" - {failure}")
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="localmind-ml", description="LocalMind ML Pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser("build-data", help="Fetch free open datasets and build zero-leakage SFT snapshot")
    p_data.add_argument("--output-dir", default="data/processed")
    p_data.add_argument("--target-size", type=int, default=2000)
    p_data.add_argument("--seed", type=int, default=42)
    p_data.set_defaults(func=_cmd_build_data)

    p_train = sub.add_parser("train-qlora", help="Run 4-bit QLoRA SFT on RTX 4060")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--dry-run", action="store_true")
    p_train.set_defaults(func=_cmd_train_qlora)

    p_export = sub.add_parser("export-gguf", help="Merge LoRA adapter and quantize to GGUF Q4_K_M")
    p_export.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    p_export.add_argument("--adapter-dir", required=True)
    p_export.add_argument("--output-dir", default="artifacts/gguf")
    p_export.add_argument("--llama-cpp-dir", required=True)
    p_export.add_argument("--quant-type", default="Q4_K_M")
    p_export.add_argument("--output-name", default="localmind-qwen3-1.7b-rag-v1-q4km")
    p_export.add_argument("--manifest-path", default="")
    p_export.add_argument("--download-url", default="local://usb-import")
    p_export.set_defaults(func=_cmd_export_gguf)

    p_eval = sub.add_parser("eval-gguf", help="Evaluate GGUF predictions and log metrics to MLflow")
    p_eval.add_argument("--gguf", required=True)
    p_eval.add_argument("--test-jsonl", required=True)
    p_eval.add_argument("--run-name", required=True)
    p_eval.add_argument("--predictions-jsonl", default="")
    p_eval.add_argument("--llama-cli", default="llama-cli")
    p_eval.add_argument("--llama-bench", default="")
    p_eval.add_argument("--n-predict", type=int, default=256)
    p_eval.add_argument("--n-ctx", type=int, default=4096)
    p_eval.add_argument("--max-samples", type=int, default=0)
    p_eval.add_argument("--override-tps", type=float, default=None)
    p_eval.add_argument("--output-json", default="")
    p_eval.add_argument("--mlflow-uri", default="sqlite:///mlflow.db")
    p_eval.add_argument("--experiment", default="localmind-eval")
    p_eval.set_defaults(func=_cmd_eval_gguf)

    p_gate = sub.add_parser("check-gate", help="Run fail-closed promotion gates comparing candidate vs base")
    p_gate.add_argument("--baseline-json", required=True)
    p_gate.add_argument("--candidate-json", required=True)
    p_gate.set_defaults(func=_cmd_check_gate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
