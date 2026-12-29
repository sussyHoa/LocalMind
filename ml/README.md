# LocalMind ML Pipeline (`ml/`)

Reproducible pipeline to fine-tune **`Qwen/Qwen3-1.7B`** into **`LocalMind-1.7B`** (4-bit QLoRA on NVIDIA RTX 4060 Laptop 8 GB VRAM), export **`GGUF Q4_K_M`**, verify SHA-256, and prove quality gains over base `Qwen3-1.7B` in **MLflow** via fail-closed promotion gates.

## 1. Run CPU Unit Tests (Fast, Offline)

```powershell
cd "d:\project AI\ml"
uv sync --extra dev
uv run pytest -v
```

## 2. Install GPU Training Dependencies (For Real RTX 4060 Run)

`uv.lock` resolves PyPI's default CPU-only Windows `torch` wheel for lightweight CI. When running real GPU training, install the CUDA wheel matching your NVIDIA driver (`CUDA 13.2` / `cu128`+) and pass **`--no-sync`** on subsequent `uv run` calls so `uv` does not revert PyTorch back to CPU-only:

```powershell
cd "d:\project AI\ml"
uv sync --extra dev --extra train
uv pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
# Verify GPU is active before training:
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. End-to-End Training & Export Workflow

### Step A — Build Free Bilingual RAG Dataset (~2,000 examples, zero doc leakage)
```powershell
uv run --no-sync localmind-ml build-data --output-dir data/processed --target-size 2000 --seed 42
```

### Step B — Dry-Run Validation (CPU)
```powershell
uv run --no-sync localmind-ml train-qlora --config configs/qwen3_1_7b_qlora.yaml --dry-run
```

### Step C — Real QLoRA 4-Bit Training on RTX 4060 (~30–60 min)
```powershell
uv run --no-sync localmind-ml train-qlora --config configs/qwen3_1_7b_qlora.yaml
```

### Step D — Merge Adapter & Quantize to GGUF `Q4_K_M`
Requires a local clone/build of `llama.cpp` (with `convert_hf_to_gguf.py` and `llama-quantize.exe`):
```powershell
uv run --no-sync localmind-ml export-gguf `
  --base-model Qwen/Qwen3-1.7B `
  --adapter-dir artifacts/lora/localmind-qwen3-1.7b-rag-v1 `
  --output-dir artifacts/gguf `
  --llama-cpp-dir "C:\tools\llama.cpp" `
  --manifest-path artifacts/model-manifest.json
```

### Step E — Evaluate Base vs Fine-Tuned & Check Promotion Gate
Use `--llama-bench` so `eval_decode_tps` measures steady-state decode speed rather than cold model-load time:
```powershell
uv run --no-sync localmind-ml eval-gguf `
  --gguf artifacts/gguf/qwen3-1.7b-base-q4km.gguf `
  --test-jsonl data/processed/test.jsonl `
  --llama-cli "C:\tools\llama.cpp\llama-cli.exe" `
  --llama-bench "C:\tools\llama.cpp\llama-bench.exe" `
  --run-name base-qwen3-1.7b `
  --output-json artifacts/eval-base.json

uv run --no-sync localmind-ml eval-gguf `
  --gguf artifacts/gguf/localmind-qwen3-1.7b-rag-v1-q4km.gguf `
  --test-jsonl data/processed/test.jsonl `
  --llama-cli "C:\tools\llama.cpp\llama-cli.exe" `
  --llama-bench "C:\tools\llama.cpp\llama-bench.exe" `
  --run-name localmind-qwen3-1.7b-rag-v1 `
  --output-json artifacts/eval-candidate.json

uv run --no-sync localmind-ml check-gate `
  --baseline-json artifacts/eval-base.json `
  --candidate-json artifacts/eval-candidate.json
```

### Step F — Inspect Results in MLflow UI
```powershell
uv run --no-sync mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open `http://localhost:5000` in your browser.
