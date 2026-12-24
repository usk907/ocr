# Human corner review

From the repository PowerShell terminal, launch:

```powershell
.\.venv\Scripts\python.exe -B experiments\display_alignment\corner_labeler.py --run training\display_alignment\v20261222T070633670746Z
```

The session has 43 hash-verified source images. The first 10 are the pilot. Original images and existing approved box annotations remain untouched. Orange lines show the existing approved box; green lines show the current corner draft. The preview first applies EXIF orientation, then the entered continuous correction angle (positive means counterclockwise), then scales for display.

1. Enter your reviewer name. Enter any numeric correction angle and select **Apply rotation** until the display reads upright.
2. Click complete display corners in corrected reading order: **1 TL → 2 TR → 3 BR → 4 BL**. Keep any decimal/fractional display within the quadrilateral. Use **Undo** or **Reset** to correct clicks. Review complete display coverage yourself; geometry checks cannot establish semantic correctness.
3. Select **Save pending**. This validates bounds, convexity, corrected corner order, and transform round trip. It records full precision raw image coordinates, original dimensions, EXIF orientation, correction angle, exact preview transform, source image hash, source box record, reviewer, and timestamp. Saved labels are pending and unapproved.
4. Inspect the original overlay and rectified crop under `corner_review/overlays` (named by source hash). Enter the reviewer name and select **Approve explicitly** only after verifying the reading orientation and complete display. The confirmation is the human approval action. Saving a changed label clears its approval and invalidates pilot approval.
5. **Skip** records a skipped status and removes approval. After all 10 pilot labels have been approved and their overlays/crops inspected, select **Approve pilot review / unlock queue**. This is a separate explicit confirmation. A skipped pilot cannot satisfy the ten-image approval gate; it needs review and labeling before proceeding. Then use **Next** to continue through the other 33 images.

Existing saved annotation/report files receive timestamped copies in `corner_review/backups` before atomic replacement. Source labels are never written. Restarts resume the session. Unsaved navigation prompts before discarding edits. The queue hash is checked on resume and source image hashes are checked before display, save, approval and reporting.

Generate a current count and validation report:

```powershell
.\.venv\Scripts\python.exe -B experiments\display_alignment\corner_labeler.py --run training\display_alignment\v20261222T070633670746Z --report
```

The report lists statuses (including approved, pending, skipped, and unlabeled) and a separate invalid geometry/source count. No image is labeled or approved automatically, and the tool has no training action. An unlabeled record is not a valid training target even when the invalid saved-label count is zero.

Validation performed during implementation: synthetic arbitrary-angle/EXIF transform round trips, inverse canvas mapping, semantic vertex identity under 180° rotation, invalid ordering/bounds/degenerate point rejection, and backup preservation. These checks validate the tool, not the human pilot. The 10-image pilot remains pending actual human clicks and review.
