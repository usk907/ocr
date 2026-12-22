# Local ↔ Colab transfer guide

## Before any transfer

Colab is a third-party cloud environment. Confirm company approval before transferring company data or proprietary source. This workflow never uploads automatically. Transfer credentials are forbidden; create credentials only in a managed secret store if a separate approved workflow requires them.

## Prepare the private source repository

Follow [GITHUB_PRIVATE_REPO.md](GITHUB_PRIVATE_REPO.md) to create and populate a dedicated private repository manually after approval. The Colab notebook clones from that repository using a read-only token stored in Colab Secrets; no token is embedded in the source.

## Open the notebook and send the isolated package to Colab

1. Review the files in `experiments/OdoOCR/`; remove local labels or generated images if present.
2. If using notebook file upload rather than opening it from private GitHub, upload only `notebooks/OdoOCR_GPU_Training.ipynb`. For source, use the private GitHub checkout; do not upload a package archive containing local runtime data.
3. If a reviewed manual archive is needed, include only approved source/config/docs/notebook files and exclude datasets, labels, run files, API keys, `.venv`, backups, Git history and benchmark artifacts:

```powershell
Compress-Archive -Path experiments\OdoOCR\* -DestinationPath OdoOCR_colab.zip -Force
```

4. Check the package version/hash before running. Install only in the Colab VM environment.

## Read an approved dataset from Drive

1. Obtain approval for the particular dataset and Google account/project.
2. Set `ALLOW_GOOGLE_DRIVE_ACCESS = True` and mount Drive explicitly.
3. Point `MANIFEST` and `IMAGE_ROOT` to the approved read-only dataset location. The training script reads images; it does not copy them.
4. Save checkpoints to a dedicated approved run folder only if persistence across Colab disconnects is needed. That writes model checkpoints/metrics to Drive; it does not upload the training images.

## Return only reviewed artifacts

1. Review test metrics, predictions and data leakage checks before export.
2. After approval, copy only `best.pt`, `odocr_crnn.onnx`, `odocr_crnn.vocab.txt`, metrics and provenance/license metadata to a dedicated Drive artifact folder.
3. Download that artifact folder manually to `experiments/OdoOCR/runs/<run-id>/` and record source commit/package hash, config, data manifest hash, model hashes and license evidence.
4. Keep the artifact out of production. CPU ONNX export is a research handoff only; production integration, API behavior and deployment need a separate review.
