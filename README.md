# CFPB Synthetic Data (CFPBSyntheticData)

A small toolkit to create, preprocess, fine-tune and export a GPT-2 model with CFPB complaint data — plus a small Gradio-based demo app for inference.

This repo includes helpers to: preprocess the CFPB complaint CSV, create a cleaned dataset for training, fine-tune GPT-2, export and quantize the ONNX model, and run a quick web demo using Gradio.

---

## Table of Contents

- Project overview
- Repo layout
- Prerequisites
- Install (recommended)
- Data processing
- Training
- ONNX export
- Quantization
- Demo / Serve (Gradio)
- Debugging tips & known issues
- Additional notes

---

## Project Overview

This repository demonstrates a small workflow:

- Preprocess the CFPB complaints CSV to produce cleaned text samples.
- Fine-tune a GPT-2 model on cleaned complaint texts.
- Export a trained model to ONNX (or use Optimum exporters) and optionally quantize it for smaller, faster inference.
- Provide a small Gradio web UI for demo inference using the exported/quantized ONNX model.

---

## Repo Layout

- `data/`
  - `cfpb_complaints.csv` — raw dataset (provided)
  - `dataset_loader.py` — CSV chunked preprocessing script (creates `clean_cfpb_5k.csv` by default)
  - `preprocess.py` — cleaning + tokenization helpers

- `models/`
  - `train.py` — model training script that uses `models.dataset_loader.ComplaintDataset`
  - `dataset_loader.py` — `ComplaintDataset` torch Dataset class (tokenizes the cleaned CSV)
  - `export_onnx.py` — torh.onnx-based exporter (tries to call export and falls back to recommended Optimum CLI)
  - `export_gpt2_onnx_simple.py` — simple Optimum-based exporter sample
  - `quantize.py` — quantize an ONNX model using onnxruntime quantization
  - `output_gpt2_fast/` — default `Config.output_dir` location for trained weights and ONNX files

- `gradio_app/`
  - `app.py` — small Gradio-based demo using ONNX Runtime inference (expects a quantized ONNX model by default)

- `utils/`
  - `config.py` — configuration values (paths, defaults)
  - `tokenizer_utils.py` — helper to load GPT-2 tokenizer

- `venv/` — project virtual environment (optional)

---

## Prerequisites

- OS: Windows (commands below use PowerShell syntax)
- Python 3.11+ recommended (the project used a venv with Python 3.11)
- Typical Python packages you'll need (these are examples, please pin exact versions for your environment):
  - torch
  - transformers
  - datasets
  - pandas
  - numpy
  - gradio
  - onnx, onnxruntime, onnxscript
  - optimum[onnxruntime]
  - onnxruntime-tools (if needed)

We recommend creating a virtual environment and installing packages there.

---

## Install (Recommended: new venv)

```powershell
# From repository root:
python -m venv venv
& .\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install core libraries (adjust versions for your needs):
python -m pip install torch transformers datasets pandas numpy gradio onnx onnxruntime onnxscript optimum[onnxruntime]
# Optional utilities:
python -m pip install onnxruntime-tools
```

To pin the currently installed packages: `python -m pip freeze > requirements.txt`.

---

## Data Processing

Preprocess the CFPB CSV into a cleaned dataset. By default the `Config` points to `data/clean_cfpb_5k.csv`.

```powershell
# The script reads `data/cfpb_complaints.csv`, runs cleaning and outputs `data/clean_cfpb_5k.csv`.
python -m data.dataset_loader
```

Notes:
- The loader processes input in chunks to avoid memory spikes.
- `data/preprocess.py` contains the cleaning pipeline and a `preprocess_dataset` function that accepts a path, a Hugging Face dataset dict, or a pandas DataFrame.

---

## Training

Fine-tune a GPT-2 model using the training script in `models/train.py`. By default model artifacts are stored in `models/output_gpt2_fast`.

```powershell
# Run training (recommended to use the module form so packages import correctly):
python -m models.train
```

Notes:
- `models/train.py` loads `utils.config.Config` for options (batch size, epochs, model name), and uses `models.dataset_loader.ComplaintDataset` to generate Torch training data.
- The dataset object returns `input_ids`, `attention_mask` and `labels` so Hugging Face Trainer can compute loss.

---

## Export to ONNX

### Option A: Torch ONNX exporter (experimental)

`models/export_onnx.py` tries to export using `torch.onnx.export` with an internal wrapper to avoid `past_key_values` (i.e. `use_cache=False`) and to return only logits. This is less reliable for large transformer models in the new PyTorch export path.

```powershell
# Torch exporter (may fail for model internals; use outset to debug step-by-step)
python -m models.export_onnx
```

If you see errors from `torch.export` or FakeTensor path errors (e.g., `FakeTensor` errors during the export), use the Optimum exporter below.

### Option B: Hugging Face Optimum ONNX exporter (recommended)

This is more robust, since it understands transformer patterns and can export decoder/past variants for generation models:

```powershell
# Recommended (Optimum):
python -m optimum.exporters.onnx -m models/output_gpt2_fast models/output_gpt2_fast/onnx --task text-generation --opset 18 --device cpu
```

Outputs will be stored under `models/output_gpt2_fast/onnx/` and include `model.onnx`, tokenizer files, and config.

---

## Quantization (ONNX)

The `models/quantize.py` script dynamically quantizes the ONNX file (weight quantization to QInt8) using ONNX Runtime quantization utilities.

```powershell
# Path to ONNX export, or let it search under Config.output_dir
python -m models.quantize --onnx-path models/output_gpt2_fast/onnx/model.onnx
# or auto-export first with Optimum (if not present):
python -m models.quantize --export-if-missing
```

This produces `model_quant.onnx` in the configured `output_dir` and is intended for CPU inference with ONNX Runtime.

---

## Serve: Gradio demo

The Gradio app is in `gradio_app/app.py`. It expects a quantized model at `models/output_gpt2_fast/model_quant.onnx` (or you can adjust `Config.output_dir` in `utils/config.py`). The app uses ONNX Runtime to perform inference.

```powershell
# Start the Gradio app from project root:
python -m gradio_app.app
# Visit http://127.0.0.1:7860 to test the UI
```

Notes:
- The app lazily loads the ONNX session/tokenizer at first inference so importing the app module does not require the ONNX model to be present.
- If the ONNX model expects `position_ids` input, the app will compute them automatically from `input_ids`.

---

## Debugging tips / Known issues

- Module import errors (e.g., `ModuleNotFoundError: No module named 'models'` or `utils`) are commonly due to running the script directly from a different working directory. Use `python -m models.train` or add the project root to `sys.path` in your run script. The codebase now contains `sys.path` insertion guards in key modules to help.

- `pip` dependencies:
  - If you see "No module named 'datasets'" or other missing libs, run:
    ```powershell
    python -m pip install datasets
    ```

- ONNX export:
  - `torch.onnx.export` and the new `torch.export` workflow can raise errors for complex Transformer internals; for failed exports, use Optimum's ONNX exporter which tends to handle generation-specific patterns and `past_key_values` properly.
  - If you get errors referencing `FakeTensor` or `'get_seq_length' attribute`, try the `use_cache=False` wrapper (see `models/export_onnx.py`), or use the Optimum exporter.

- Gradio (app) runtime errors relating to missing inputs: ONNX exports occasionally require `position_ids`. The Gradio app automatically computes `position_ids` for you when it is required by the model inputs.

- Debugger connection issues (ConnectionRefusedError): if using VS Code debug via `debugpy`, ensure you installed `debugpy` in the project's venv and your launch config uses the module format or attaches to the right port. Example `launch.json` snippet:

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Python: Module (app)",
      "type": "python",
      "request": "launch",
      "module": "gradio_app.app",
      "console": "integratedTerminal",
      "justMyCode": true
    }
  ]
}
```

Run the app directly via PowerShell to validate it works before adding the debugger.

---

## Helpful one-liner checks

- Check Python path being executed:
```powershell
& .\venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
```

- Quick test for ONNX Runtime and tokenizer:
```powershell
python - <<'PY'
from transformers import GPT2Tokenizer
import onnxruntime
print('onnxruntime version:', onnxruntime.__version__)
print('tokenizer check: ', GPT2Tokenizer.from_pretrained('gpt2').bos_token)
PY
```

---

## Contributing

Contributions welcome — feel free to open issues or PRs with changes for more robust ONNX export paths, inference optimizations, or dataset handling.

---

## License

Add your own license here — this repo is currently provided as an example / demo.
