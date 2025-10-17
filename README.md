# MedGemma Reasoner (Path‑RAG Tool)

This folder provides a **descriptions → LLM** pipeline for Path‑RAG:
- **Image → captions** via a lightweight BLIP captioner
- **Captions → final answer** via **Google Gemma** (e.g., `google/gemma-2b-it` or `google/gemma-2-2b-it`)

It runs in its **own virtual environment** so it won’t conflict with your main project or with other VLM stacks.

---

## Folder layout

```
tools/medgemma/
  config/                # YAML config (model repos, device, I/O)
  src/
    caption/             # BLIP captioner
    graph/               # CLI entrypoint: medgemma_run.py
    utils/               # model loading utilities
  artifacts/             # outputs (answers, last_run.json) — not committed
  data/                  # images or captions for smoke/tests — not committed
  Makefile               # smoke / run helpers
  requirements.txt       # base dependencies (install Torch separately)
```

---

## Setup

> **Tip:** Use a Python that includes the `lzma` module (standard on most system Pythons).

```bash
# from tools/medgemma/
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch matching your CUDA (example for cu124; adjust as needed)
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision torchaudio

# Rest of deps
pip install -r requirements.txt
pip install "transformers[torchvision]>=4.41" timm accelerate sentencepiece pillow

# (If required) authenticate to Hugging Face Hub for gated models
huggingface-cli login
```

---

## Quick runs

### 1) Captions‑only smoke (no images required)
```bash
mkdir -p data artifacts/answer
printf '%s\n' '[
  "H&E-stained section with scattered lymphocytes and moderate nuclear pleomorphism.",
  "Glandular structures with irregular lumina; stroma shows mild fibrosis."
]' > data/captions.json

.venv/bin/python -m src.graph.medgemma_run   --question "Summarize pathology findings from these patches."   --captions-file data/captions.json   --out artifacts/answer/medgemma_smoke.json   --k 3
```

### 2) Image → caption → MedGemma
Place a handful of **.jpg / .png / .tif / .tiff** tiles under `data/images/` (subfolders OK), then:

```bash
make smoke
# or:
.venv/bin/python -m src.graph.medgemma_run   --question "Summarize pathology findings from these patches."   --image-folder data/images   --out artifacts/answer/medgemma_smoke.json   --k 3
```

**Outputs**
- `artifacts/answer/medgemma_smoke.json` — final answer + captions + metadata  
- `artifacts/last_run.json` — run summary (repo, device, records_seen)

> If memory is tight, you can enable 4‑bit loading for Gemma:
> ```bash
> export LOAD_4BIT=1
> ```

---

## Configuration

`config/default.yaml` controls the tool behavior:
- `models.medgemma_repo`: `google/gemma-2b-it` (or `google/gemma-2-2b-it`)
- `models.blip_repo`: `Salesforce/blip-image-captioning-base`
- `runtime.device`: `"cuda"` or `"cpu"`
- `runtime.load_4bit`: `false` (turn on via `LOAD_4BIT=1`)
- `runtime.k_captions`: how many captions to pass to the LLM
- `io.out_dir`, `io.last_run`: artifact locations

---

## Getting histopathology tiles (do **not** commit images)

Use any of these well‑known sources and copy 10–50 tiles into `data/images/`:

- **Kather CRC tiles** (NCT‑CRC‑HE‑100K / CRC‑VAL‑HE‑7K) — classic H&E patches.  
- **PatchCamelyon (PCam)** — lymph‑node patches.  
- **BreakHis** — breast histopathology (multiple magnifications).

Examples (after you extract locally):
```bash
# copy 20 tiles into the tool folder
find /path/to/unzipped_dataset -iregex '.*\.\(jpg\|jpeg\|png\|tif\|tiff\)$'   | head -n 20 | xargs -I{} cp "{}" data/images/
```

> Recommendation: keep **datasets and images out of git**. See the .gitignore suggestion below.

---

## Programmatic use from your agent

Call the tool via subprocess so it stays isolated in its own venv:

```python
import os, json, subprocess, pathlib

TOOL = pathlib.Path("tools/medgemma")  # or set MEDGEMMA_TOOL_DIR
PY   = TOOL / ".venv/bin/python"
CFG  = TOOL / "config/default.yaml"
OUT  = TOOL / "artifacts/answer/out.json"

def medgemma_reason(question, image_folder, k=3, timeout=1200):
    env = os.environ.copy()
    # env["LOAD_4BIT"] = "1"  # enable if needed
    cmd = [str(PY), "-m", "src.graph.medgemma_run", "--config", str(CFG),
           "--question", question, "--image-folder", str(image_folder),
           "--out", str(OUT), "--k", str(k)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, cwd=str(TOOL))
    r.check_returncode()
    return json.loads(OUT.read_text())
```

---

## Troubleshooting

- **Hugging Face 401/404 errors** — log in and accept Gemma’s license on the Hub.  
- **`ModuleNotFoundError: _lzma`** — use a Python build with `lzma` enabled or rebuild with `liblzma-dev` present.  
- **Torch/CUDA mismatch** — install a Torch wheel compatible with your driver (e.g., `cu118`, `cu121`, `cu124`).  
- **`datasets` v3 script error** — prefer direct file copies, `huggingface_hub.snapshot_download`, or install `datasets<3` for older dataset loaders.

---

## Git hygiene

Do **not** commit large artifacts or dataset images. Suggested entries:

```
# venv & caches
.venv/
__pycache__/
.cache/
.huggingface/

# run artifacts & data
artifacts/
data/
!data/.gitkeep
```

Create `data/.gitkeep` if you want the folder tracked without content.

---

## Licenses & Terms

- Code in this folder: project’s chosen license (e.g., MIT/Apache‑2.0).  
- Model weights: **Google Gemma** terms on the Hugging Face Hub.  
- Datasets: follow each dataset’s license (e.g., Kather: CC BY 4.0; others vary).
