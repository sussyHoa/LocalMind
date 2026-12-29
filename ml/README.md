# LocalMind ML Pipeline (`ml/`)

Reproducible pipeline to fine-tune **`Qwen/Qwen3-1.7B`** into **`LocalMind-1.7B`** (4-bit QLoRA on NVIDIA RTX 4060 Laptop 8 GB VRAM), export **`GGUF Q4_K_M`**, verify SHA-256, and prove quality gains over base `Qwen3-1.7B` in **MLflow** via fail-closed promotion gates.

## 1. Run CPU Unit Tests (Fast, Offline)

```powershell
cd "d:\project AI\ml"
uv sync --extra dev
uv run pytest -v
```

## 2. Install GPU Training Dependencies (For Real RTX 4060 Run)

```powershell
cd "d:\project AI\ml"
uv sync --extra dev --extra train
# If torch installs CPU-only wheel on Windows, install CUDA wheel explicitly:
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## 3. End-to-End Training & Export Workflow

### Step A — Build Free Bilingual RAG Dataset (~2,000 examples)
```powershell
uv run localmind-ml build-data --output-dir data/processed --target-size 2000 --seed 42
```

### Step B — Dry-Run Validation (CPU)
```powershell
uv run localmind-ml train-qlora --config configs/qwen3_1_7b_qlora.yaml --dry-run
```

### Step C — Real QLoRA 4-Bit Training on RTX 4060 (~30–60 min)
```powershell
uv run localmind-ml train-qlora --config configs/qwen3_1_7b_qlora.yaml
```

### Step D — Merge Adapter & Quantize to GGUF `Q4_K_M`
Requires a local clone/build of `llama.cpp` (with `convert_hf_to_gguf.py` and `llama-quantize.exe`):
```powershell
uv run localmind-ml export-gguf `
  --base-model Qwen/Qwen3-1.7B `
  --adapter-dir artifacts/lora/localmind-qwen3-1.7b-rag-v1 `
  --output-dir artifacts/gguf `
  --llama-cpp-dir "C:\tools\llama.cpp" `
  --manifest-path artifacts/model-manifest.json
```

### Step E — Evaluate Base vs Fine-Tuned & Check Promotion Gate
```powershell
uv run localmind-ml eval-gguf `
  --gguf artifacts/gguf/qwen3-1.7b-base-q4km.gguf `
  --test-jsonl data/processed/test.jsonl `
  --run-name base-qwen3-1.7b `
  --output-json artifacts/eval-base.json

uv run localmind-ml eval-gguf `
  --gguf artifacts/gguf/localmind-qwen3-1.7b-rag-v1-q4km.gguf `
  --test-jsonl data/processed/test.jsonl `
  --run-name localmind-qwen3-1.7b-rag-v1 `
  --output-json artifacts/eval-candidate.json

uv run localmind-ml check-gate `
  --baseline-json artifacts/eval-base.json `
  --candidate-json artifacts/eval-candidate.json
```

### Step F — Inspect Results in MLflow UI
```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open `http://localhost:5000` in your browser.
