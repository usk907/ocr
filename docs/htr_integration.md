# HTRNet Optional Secondary Recognizer Integration

## Overview
- Module: `htr_inference.py` (CNN + 3-layer BiLSTM + `CTCtopB` matching `georgeretsi/HTR-best-practices/models.py`).
- Checkpoint verified: `132` tensors, `7,368,177` parameters, output shapes `(128, 1, 80)` for both RNN main head and CNN shortcut head (`79` characters + CTC blank index `0`).
- **Missing artifact**: `classes.npy` (79-character vocabulary ordering) is NOT present in the repository or Downloads. Exact character ordering cannot be invented; live text decoding fails safely until `classes.npy` is supplied.
- PyTorch (`torch`) is NOT added to `requirements.txt` to keep the default EC2 production footprint minimal. `torch` is imported lazily inside `HTRRecognizer.load()`.

## Environment Configuration (`server_config.py`)
All flags default to disabled:

```env
HTR_ENABLED=false
HTR_MODEL_PATH=/opt/ocr/models/htrnet/best_model.pt
HTR_CLASSES_PATH=/opt/ocr/models/htrnet/classes.npy
HTR_BILL_MODE=off                # off | shadow | experimental
HTR_ODOMETER_MODE=off            # off | shadow | experimental
HTR_DEVICE=cpu
HTR_DECODER=greedy               # greedy | beam
HTR_MAX_BATCH_SIZE=2             # capped at 4
HTR_INFERENCE_TIMEOUT_SECONDS=10
HTR_CPU_THREADS=1
HTR_MIN_AVAILABLE_RAM_MB=200
HTR_SHADOW_LOG_PATH=             # optional JSONL output file
```

- `off`: never loads HTRNet or alters any OCR path.
- `shadow`: logs side-by-side RapidOCR vs HTRNet comparisons to logger `ocr.htr_shadow` (and optional `HTR_SHADOW_LOG_PATH`) without altering API responses, acceptance decisions, or parsers.
- `experimental`: test-only helper functions (`run_bill_htr_experimental`, `run_odometer_htr_experimental`); never invoked on production HTTP routes.

## Candidate Region Heuristic (`select_handwriting_candidates`)
RapidOCR confidence does NOT reliably distinguish handwriting from printed text. The selector only bounds CPU work:
- Requires valid OCR box, height >= 12 px, width >= 16 px, height <= 35% of page height.
- `bill_type="written"`: inspects up to `max_regions` lines ordered lowest RapidOCR confidence first.
- Otherwise (`auto`/`text`): inspects only lines with RapidOCR confidence `< 0.88`.
- Never applies spell correction to amounts, invoice numbers, dates, codes, IDs, or odometer digits.
- Odometer shadow excludes `analog_dial` / `analog_dial_possible` images.

## Benchmarking (`benchmarks/compare_htr.py`)
```bash
python benchmarks/compare_htr.py \
  --manifest path/to/manifest.json \
  --output-dir benchmarks/results \
  --model-path /opt/ocr/models/htrnet/best_model.pt \
  --classes-path /opt/ocr/models/htrnet/classes.npy \
  --decoder greedy
```

Outputs: `bill_comparison.csv`, `odometer_comparison.csv`, `summary.json`, `failed_cases.json`.
Keep real invoice/odometer samples outside Git unless explicitly approved.

## Low-Memory EC2 Guidance (1 GB RAM / 2 vCPU)
- Store `best_model.pt` and `classes.npy` outside the public web root (e.g. `/opt/ocr/models/htrnet/`).
- Keep `HTR_ENABLED=false` in production until ground-truth benchmarks prove net accuracy gain on handwritten bills (and keep `HTR_ODOMETER_MODE=off` unless digital odometer benchmarks improve).
- Do NOT co-host PyTorch + RapidOCR in the same 1 GB RAM Uvicorn worker if RSS headroom drops below 200 MiB; run HTRNet in a separate worker or larger instance if enabled.
- Never commit `best_model.pt` or `classes.npy` to Git.
