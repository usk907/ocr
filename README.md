# OdoOCR GPU research package

This isolated package supports research training for odometer display crops. It does not replace or modify the current production `RapidOCR` service, API, Java client, or AWS deployment. Training is not started by setup or notebook import.

## Contents

- `notebooks/OdoOCR_GPU_Training.ipynb` — Colab GPU workflow with opt-in Drive access.
- `docs/GITHUB_PRIVATE_REPO.md`, `docs/COLAB_FIRST_RUN.md` — private source-repository preparation and first synthetic GPU smoke steps.
- `src/odocr/model.py` — small variable-width CTC CRNN for digit-and-decimal sequences.
- `scripts/generate_synthetic.py` — synthetic mechanical rolling-wheel and digital LCD crops.
- `scripts/split_dataset.py` — group-exclusive train/validation/independent-test split.
- `scripts/train.py` — automatic CUDA detection, CUDA mixed precision, gradient accumulation, atomic checkpoints and resume.
- `scripts/evaluate.py` — loss, character accuracy, exact reading accuracy and decimal placement metrics.
- `scripts/export_onnx.py`, `scripts/predict_onnx.py` — dynamic-width ONNX export and CPU inference.
- `scripts/paddle_finetune.py` — dry-run-first license-gated launcher for a compatible official PaddleOCR checkpoint.
- `configs/` — default settings, candidate-model license notes and checkpoint provenance template.
- `docs/` — data privacy, model licensing, and local/Colab transfer instructions.

## Runtime isolation

All code, checkpoints, data manifests and exports stay below `experiments/OdoOCR/`. The existing production service remains the authoritative OCR path. A trained ONNX model is only an experimental artifact; integrating it into production requires a separate review and explicit code change.

## Hardware profiles

- **Colab GPU:** choose a GPU runtime. The trainer selects CUDA automatically and enables FP16 autocast only on CUDA. Set the run output path to approved Google Drive storage if checkpoints must survive VM disconnects.
- **Local RTX 3050 4 GB:** use a CUDA-enabled PyTorch wheel compatible with the installed NVIDIA driver, `batch_size: 4`, `grad_accum_steps: 8`, `max_width: 256`, `num_workers: 0`, and `amp: "auto"`. The supplied defaults are small but may need further reduction for large crops.
- **CPU fallback:** the same code runs without CUDA, with mixed precision disabled.

The notebook obtains package files from a dedicated private GitHub repository using a read-only token in Colab Secrets. The local Git repository stages an explicit source-only allowlist and contains no configured Git remote credentials. It never pushes automatically.

Install into a dedicated environment; do not install these training packages into the production environment. PyTorch installation is host-specific and intentionally not pinned by the requirements files.

```powershell
python -m venv .venv-odocr
.venv-odocr\Scripts\python.exe -m pip install --upgrade pip
# Install the PyTorch wheel matching this machine's CUDA/driver from pytorch.org.
.venv-odocr\Scripts\python.exe -m pip install -r experiments\OdoOCR\requirements-training.txt
```

```bash
python -m venv .venv-odocr
source .venv-odocr/bin/activate
# Install the Colab/local CUDA-matched PyTorch wheel first.
python -m pip install -r experiments/OdoOCR/requirements-training.txt
```

## Dataset and run workflow

See [data and privacy](docs/DATA_AND_PRIVACY.md) for the required labeled-crop manifest, group IDs, Drive access safeguards and synthetic-data workflow. A labeled row requires `path`, `reading`, and `group_id`; grouping by meter/device/session prevents related images from leaking across splits.

```bash
python experiments/OdoOCR/scripts/generate_synthetic.py --output experiments/OdoOCR/data_synthetic --count 3000 --groups 30
python experiments/OdoOCR/scripts/split_dataset.py --manifest experiments/OdoOCR/data_synthetic/manifest.csv --output-dir experiments/OdoOCR/splits
python experiments/OdoOCR/scripts/train.py --train experiments/OdoOCR/splits/train.csv --validation experiments/OdoOCR/splits/validation.csv --image-root experiments/OdoOCR/data_synthetic --output-dir experiments/OdoOCR/runs/local_001 --config experiments/OdoOCR/configs/rtx3050_4gb.json
# To resume after a disconnect, add --resume experiments/OdoOCR/runs/local_001/last.pt
python experiments/OdoOCR/scripts/evaluate.py --checkpoint experiments/OdoOCR/runs/local_001/best.pt --manifest experiments/OdoOCR/splits/test.csv --image-root experiments/OdoOCR/data_synthetic --output experiments/OdoOCR/runs/local_001/test_predictions.csv
python experiments/OdoOCR/scripts/export_onnx.py --checkpoint experiments/OdoOCR/runs/local_001/best.pt --output experiments/OdoOCR/runs/local_001/odocr_crnn.onnx
```

Keep the independent test split out of training and model selection. Checkpoint and metric outputs are written locally unless the user explicitly selects a Drive output folder.

## Existing model weights and fine-tuning

The official RapidOCR model notice identifies models registered in its registry, including PP-OCRv6 artifacts, as Apache-2.0; the local PP-OCRv6 ONNX files are covered and their SHA-256 values are recorded in [approved_models.json](configs/approved_models.json). ONNX inference weights are not directly trainable. For PP-OCRv6 fine-tuning, supply a compatible official PaddleOCR training checkpoint/config and a manually verified, hash-matched sidecar; the launcher is dry-run unless `--execute` is supplied. See [model licensing](docs/MODEL_LICENSING.md).

The local VisionState wheels-v3 model card declares Apache-2.0, but that network predicts a distribution for an individual mechanical wheel, not a full reading. Its ONNX export is inference-only. The local OpenOCR model terms and `final_crnn.pth` provenance are unresolved in this project and therefore blocked from this workflow.

## No uploads or deployment

The notebook does not mount Google Drive, upload source code or dataset files, start a training run, or deploy an exported model by default. Review [transfer instructions](docs/TRANSFER.md) and get approval before sending company code or data to Colab/Drive. Never put credentials in notebook cells or manifests.
