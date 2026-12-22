# Model and weight license review

Reviewed 2026-12-16 against local project evidence and official model notices. This is an engineering provenance screen, not legal advice; verify the exact checkpoint artifact, upstream notice and data rights before use or redistribution.

| Candidate | Finding | Training use |
|---|---|---|
| RapidOCR PP-OCRv6 small detector/recognizer | RapidOCR's official model notice says registered model artifacts are Apache-2.0 and identifies the local artifact hashes. | License-compatible. The local `.onnx` files are inference exports; fine-tuning requires a compatible Paddle/PyTorch training checkpoint, matching source config and an independently checked SHA/license record. |
| VisionState wheels-v3 | Local model card says Apache-2.0 and describes its mechanical wheel classifier and dataset provenance. | License-compatible but task-specific; ONNX export is not a training checkpoint and predicts positions per segmented wheel, not whole odometer strings. |
| Local OpenOCR ONNX | Local source checkout includes an AGPL-3.0 license file; the exact weight provenance/terms are not resolved here. | Excluded until legal review explicitly approves the exact model artifact and use. |
| Local `final_crnn.pth` | No verifiable model-weight license/provenance sidecar was found in project metadata during setup. | Excluded. Do not load until exact checkpoint license and provenance are documented. |
| New OdoOCR CRNN | Architecture and training script are new isolated project code; no third-party pretrained weights are bundled. | Train from random initialization or fine-tune only from a compatible checkpoint carrying a manually verified sidecar. |

Sources:

- RapidOCR official model-weight notice: <https://github.com/RapidAI/RapidOCR/blob/main/python/MODEL_LICENSES.md>
- RapidOCR official model registry, including exact PP-OCRv6 artifact hashes: <https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/default_models.yaml>
- VisionState model card and weights license: <https://huggingface.co/oleost/VisionState>

The PP-OCRv6 wrapper accepts only `.pdparams` training checkpoints and requires a sidecar containing `license: Apache-2.0`, `license_verified: true`, exact SHA-256, source and model identity. `configs/checkpoint-license.example.json` is intentionally unverified. Do not change it to verified without checking the exact downloaded checkpoint and its license source.
