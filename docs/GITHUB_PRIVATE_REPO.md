# Private GitHub repository preparation

The local OdoOCR package is prepared as a source-only Git repository. A remote push is never automatic; it requires an explicit user request. The supplied destination `https://github.com/usk907/ocr` was confirmed private before the explicitly requested upload in this session. For a different destination, follow the alternate setup below.

## Local repository allowlist

Initialize and stage only the approved OdoOCR package files from inside `experiments/OdoOCR`:

```powershell
git init -b main
git add .gitignore README.md requirements-training.txt requirements-paddle-finetune.txt configs docs notebooks scripts src
git status --short
git diff --cached --stat
```

Before pushing, inspect `git status` and `git diff --cached --name-only`. Confirm that no dataset CSV, image, checkpoint, model weight, credential or runtime output is staged. `.gitignore` blocks common such files; still inspect the index manually.

## Create the remote only after approval

1. For a new destination, create an empty **private** repository dedicated to OdoOCR training. Do not initialize it with a README or license file. For the supplied destination, confirm it remains private and restricted to approved collaborators.
2. Set `OWNER/REPOSITORY` in the notebook's private-repository cell.
3. When you explicitly authorize publication, configure the remote and push the reviewed contents:

```powershell
git remote add origin https://github.com/OWNER/REPOSITORY.git
git push -u origin main
```

Never push data, checkpoints, model weights, credentials or unrelated project code. The current remote publication contains only the allowlisted OdoOCR files shown by `git ls-files` in the local package.

## Colab read-only access

Create a fine-grained GitHub token restricted to that single repository with **Contents: Read-only**. Add it in Colab's Secrets panel under the name `ODOOCR_GITHUB_TOKEN`, and grant access only to this notebook. Do not paste it into a notebook cell or Git URL. The bootstrap cell supplies a temporary HTTP authorization header through the Git process environment and suppresses clone error output.

Open the notebook from the private GitHub repository in Colab or upload the reviewed notebook file manually. The first setup cell clones the same repo to `/content/OdoOCR`. It verifies an existing checkout's origin instead of replacing it. It never pushes.

## Required repository shape

The clone is used as the project root; expected files include `requirements-training.txt`, `configs/`, `docs/`, `notebooks/`, `scripts/`, and `src/odocr/`. Keep production OCR modules, Java code, AWS settings, private images/labels, credentials, checkpoints, and model weights out of this repository.
