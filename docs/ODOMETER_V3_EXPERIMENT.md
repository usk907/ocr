# Experimental V3 odometer pipeline

V3 is isolated from `main.py` and the production `/analyze` and `/v2/analyze` routes. Its implementation is `analysis/v3_pipeline.py`; `benchmarks/v3_batch.py` runs V3 and, by default, the legacy and V2 paths for comparison.

## Local model paths

The batch runner defaults to:

```text
models/odometer_round3_best.pt
models/weights.pt
```

Both paths can be changed with `--detector` and `--digit-model`. The detector's display class is resolved from model metadata when possible, or selected with `--display-class-ids`. Before any image is evaluated, V3 checks that the digit model exposes the expected class mapping: `0:-`, `1:0`, through `10:9`, `11:X`, `12:odometer`. A mismatch is a startup error.

RapidOCR is called through its recognition-only `recognize_txt([crop])` method once for each of 0°, 90°, 180° and 270°. The secondary YOLO digit model is diagnostic-only. Any disagreement is preserved as an uncertainty reason and does not replace the RapidOCR reading.

## Commands

Smoke run on a few files (after placing both models at their paths):

```powershell
.\.venv\Scripts\python.exe benchmarks\v3_batch.py `
  --input dataset\train\train `
  --limit 10 `
  --output benchmarks\v3_smoke_YYYYMMDDTHHMMSS
```

Full comparison run:

```powershell
.\.venv\Scripts\python.exe benchmarks\v3_batch.py `
  --input dataset\train\train `
  --output benchmarks\v3_full_YYYYMMDDTHHMMSS
```

The runner refuses to overwrite an existing output directory. It writes `results.csv`, `results.json`, `summary.json`, `failures.json`, per-image overlays, selected crops, flagged rotation views and paged contact sheets grouped by V3 status. Pass `--ground-truth` with a verified CSV containing `image,odometer` columns to calculate exact-match accuracy. Without that file, accuracy is reported as unavailable.

## Current execution note

The input directory currently contains 865 supported images (all JPG). The supplied model attachments could not be staged into this local Windows project during this run. A one-image startup/smoke attempt therefore stopped before inference because `models/odometer_round3_best.pt` was absent. No full dataset comparison or accuracy claim was produced. The earlier Colab count was 878; the exact 13-file difference cannot be reconciled without the Colab image manifest or file list.

The five V3 unit tests pass. The existing unittest suite also completed 251 tests with one skip. One pre-existing suite test reads `dataset/raw_images/odo_0415.jpg`, which is outside the V3 input directory; this was discovered after the suite was launched and should be avoided in future runs when enforcing the image-folder restriction.
