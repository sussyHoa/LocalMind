import json
import subprocess
import sys
from pathlib import Path


def test_cli_help_lists_all_subcommands():
    proc = subprocess.run(
        [sys.executable, "-m", "localmind_ml.cli", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for cmd in ("build-data", "train-qlora", "export-gguf", "eval-gguf", "check-gate"):
        assert cmd in proc.stdout


def test_cli_check_gate_exit_codes(tmp_path: Path):
    base = {
        "overall": {
            "citation_format_valid": 0.65,
            "abstention_accuracy": 0.72,
            "language_compliance": 0.94,
            "answer_faithfulness_f1": 0.65,
        },
        "by_slice": {"vi_qa": {"answer_faithfulness_f1": 0.62}, "en_qa": {"answer_faithfulness_f1": 0.68}},
        "artifact_size_mb": 1100.0,
        "eval_decode_tps": 45.0,
    }
    good = {
        "overall": {
            "citation_format_valid": 0.92,
            "abstention_accuracy": 0.88,
            "language_compliance": 0.98,
            "answer_faithfulness_f1": 0.72,
        },
        "by_slice": {"vi_qa": {"answer_faithfulness_f1": 0.73}, "en_qa": {"answer_faithfulness_f1": 0.69}},
        "artifact_size_mb": 1110.0,
        "eval_decode_tps": 44.5,
    }
    bad = {
        **good,
        "by_slice": {"vi_qa": {"answer_faithfulness_f1": 0.73}, "en_qa": {"answer_faithfulness_f1": 0.55}},
    }

    base_p = tmp_path / "base.json"
    good_p = tmp_path / "good.json"
    bad_p = tmp_path / "bad.json"
    base_p.write_text(json.dumps(base), encoding="utf-8")
    good_p.write_text(json.dumps(good), encoding="utf-8")
    bad_p.write_text(json.dumps(bad), encoding="utf-8")

    pass_proc = subprocess.run(
        [sys.executable, "-m", "localmind_ml.cli", "check-gate", "--baseline-json", str(base_p), "--candidate-json", str(good_p)],
        capture_output=True,
        text=True,
    )
    assert pass_proc.returncode == 0
    assert "PASSED" in pass_proc.stdout

    fail_proc = subprocess.run(
        [sys.executable, "-m", "localmind_ml.cli", "check-gate", "--baseline-json", str(base_p), "--candidate-json", str(bad_p)],
        capture_output=True,
        text=True,
    )
    assert fail_proc.returncode == 1
    assert "en_qa" in fail_proc.stdout


def test_build_llama_cli_command_uses_single_turn_and_prompt_file(tmp_path: Path):
    from localmind_ml.cli import build_llama_cli_command

    cmd = build_llama_cli_command(
        llama_cli=tmp_path / "llama-cli.exe",
        gguf=tmp_path / "model.gguf",
        prompt_file=tmp_path / "prompt.txt",
        n_predict=128,
        n_ctx=2048,
    )
    assert "--single-turn" in cmd
    assert "-f" in cmd
    assert "-p" not in cmd

