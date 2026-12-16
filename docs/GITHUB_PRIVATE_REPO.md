# Private GitHub repository preparation

The local OdoOCR package is prepared for a dedicated private GitHub repository. This work does not create a remote repository, push code, or authenticate to GitHub. Those steps remain manual and require your approval.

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

1. In the approved GitHub organization, create an empty **private** repository dedicated to OdoOCR training. Do not initialize it with a README or license file.
2. Set `OWNER/REPOSITORY` in the notebook's private-repository cell.
3. After the contents approval, configure the remote and push manually:

```powershell
git remote add origin https://github.com/OWNER/REPOSITORY.git
git push -u origin main
```

No push was performed as part of this preparation.

## Colab read-only access

Create a fine-grained GitHub token restricted to that single repository with **Contents: Read-only**. Add it in Colab's Secrets panel under the name `ODOOCR_GITHUB_TOKEN`, and grant access only to this notebook. Do not paste it into a notebook cell or Git URL. The bootstrap cell supplies a temporary HTTP authorization header through the Git process environment and suppresses clone error output.

Open the notebook from the private GitHub repository in Colab or upload the reviewed notebook file manually. The first setup cell clones the same repo to `/content/OdoOCR`. It verifies an existing checkout's origin instead of replacing it. It never pushes.

## Required repository shape

The clone is used as the project root; expected files include `requirements-training.txt`, `configs/`, `docs/`, `notebooks/`, `scripts/`, and `src/odocr/`. Keep production OCR modules, Java code, AWS settings, private images/labels, credentials, checkpoints, and model weights out of this repository.
