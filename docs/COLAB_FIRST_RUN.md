# Exact first Colab GPU smoke-test steps

This smoke run uses 60 synthetic images and trains for one epoch. Full training, final test evaluation and export remain disabled by default.

## Prepare source and access

1. Review and stage the allowlisted files using [GITHUB_PRIVATE_REPO.md](GITHUB_PRIVATE_REPO.md). Manually create an empty private repository in the approved GitHub organization. No remote exists yet and no push has been made.
2. After approval, add the remote and push the reviewed local branch yourself. The repository root must contain `requirements-training.txt`, `configs/`, `docs/`, `notebooks/`, `scripts/`, and `src/odocr/`.
3. Open `notebooks/OdoOCR_GPU_Training.ipynb` from that private GitHub repository in Google Colab, or upload just that notebook manually.
4. In Colab, select **Runtime → Change runtime type → T4 GPU** (or another available NVIDIA GPU).
5. In **Secrets** (key icon), create `ODOOCR_GITHUB_TOKEN` using a fine-grained token scoped to this repository with **Contents: Read-only**. Enable notebook access for the secret. Do not paste the token into a cell.
6. In the first notebook cell, replace `OWNER/PRIVATE_REPOSITORY` with the exact `owner/repository` slug. Run the cell; it performs a shallow read-only clone into `/content/OdoOCR`.

## Run the synthetic GPU smoke

7. Run the dependency installation cell. It installs only `requirements-training.txt`; it intentionally retains Colab's preinstalled CUDA-compatible PyTorch.
8. Run GPU detection and confirm `device: cuda`, a GPU name, and `mixed_precision: True`. If CUDA is false, stop and select a GPU runtime.
9. Leave Google Drive disabled for this synthetic smoke. Run the synthetic generation and split cells.
10. Set `RUN_GPU_SMOKE_TEST = True` in its cell and run that cell. It starts one epoch on the generated synthetic crops, validates on a held-out group split, and saves `last.pt`, `best.pt`, and validation metrics under `/content/OdoOCR_smoke/run`.
11. Confirm the cell prints `GPU smoke passed` and both checkpoint files exist. This temporary smoke checkpoint is lost when the Colab VM is discarded.

## Test persistence after approval

For longer training, set `ALLOW_GOOGLE_DRIVE_ACCESS = True` only after approval, run the Drive mount cell, and set `SAVE_CHECKPOINTS_TO_DRIVE = True`. The full training command then saves `last.pt` at each epoch under the selected Drive run directory and resumes from it when present. This writes model checkpoints and metrics to Drive. It does not copy training images, but accessing company data through Colab still requires approval.

The normal full-training cell only prints a command; the actual `subprocess.run(train_cmd, check=True)` call is not enabled. Test evaluation requires `RUN_FINAL_TEST = True`; export requires `EXPORT_ONNX = True`.
