# Approved detector label reconciliation — 2026-12-24

## Decision

- The 42 records in `training/annotations/detector_annotations.json` are real historical human approvals: all 42 have `approved_by_human=true`, `annotation_status=approved`, `annotation_source=human`, `type_selected_by_human=true`, and approval/save timestamps. The source does not record a reviewer identity or the guarded UI's separate boundary-confirmation event.
- I did not import them as approved decisions. A versioned, reversible review run now presents the 41 records whose images exist in the active 865-image inventory as **reference boxes only**. A reviewer must recheck/redraw the box, enter their reviewer name, and confirm the boundary before the current workflow records approval. The 42 source records and original guarded run are unchanged. `od1.jpg` is excluded because it is absent from the active review inventory.
- No checkpoint class mapping was added. The supplied checkpoint's class means a digit strip, while the guarded workflow expects the complete odometer display window. The checkpoint gate remains blocked.
- No training or model promotion occurred.

## Inventory and provenance

| Item | Result |
|---|---:|
| Historical approved detector annotations | 42 |
| Mechanical / digital | 35 / 7 |
| Source class IDs | 0 mechanical, 1 digital |
| Source records with approval timestamps | 42 |
| Source records with reviewer identity | 0 |
| Source records with explicit `boundary_confirmed` event | 0 |
| Images and SHA-256s validated against export | 42/42 |
| Boxes within source image dimensions | 42/42 |
| Box area / image area | 0.20%–10.63% |
| Historical annotations present in current 865-image review inventory | 41 |
| Eligible approvals imported into guarded database | 0 |

The source annotation format is pixel-edge `bbox_xyxy`. The export contains YOLO normalized center/width/height labels and preserves the original pixel box and hash in `export_manifest.csv`. All source export hashes, dimensions and boxes were validated. No source records were rewritten.

The old annotation UI explicitly asks the reviewer to inspect the actual total odometer display, select mechanical/digital, and press Approve. That is sufficient evidence that the 42 entries were human-approved display-window annotations. It does not record who approved each one or a separate guarded boundary-confirmation action, so those facts were not invented during migration.

## Versioned reference migration

Created isolated run:

`dataset/train/auto_labels/legacy_reconfirm_v20261224`

It contains a copy of the original guarded run's `report.json` and `config.json`, a `legacy_reference_boxes.json` provenance ledger, and a migration README. The box-review UI now prefills those historical boxes only when this sidecar exists and displays that they are references. The sidecar records source approval fields and keeps missing reviewer identity as null. It does not create a review decision, YOLO label, or approved count.

- Reference boxes available for guarded re-review: **41**.
- Excluded historical approval: **od1.jpg**, absent from the current 865-image review inventory.
- New run review status after initialization: **0/865 reviewed; 0 approved**.
- Reversal: discard this isolated versioned run; original annotations, original active run, and approved dataset remain intact.

## Class semantics

| Source | Target meaning | Compatible? |
|---|---|---|
| Existing approved annotations | Actual total odometer display window, with mechanical/digital subtype | Yes, conceptually matches the guarded `odometer_display` box target |
| Guarded feedback workflow | Full odometer reading window; class 0 `odometer_display` | Reference target |
| `models/odometer_round3_best.pt` | Class 0 `odometer_digits` | **No** |

The checkpoint's training source is `odometer_local_labeler/odometer_local_labeler/README.txt`; it instructs annotators to label only actual digits, including the fractional wheel, and exclude `km`. Its dataset YAML names class 0 `odometer_digits`. The guarded UI asks for the complete odometer reading window. This is a real scope difference, not just a string alias. The model's source data contains pixel-identical copies of the 42 reviewed images, with checkpoint train/val exposure for 35/7 records. Human-approved boxes and checkpoint labels have mean IoU 0.716 (40/42 at least 0.5; minimum 0.307), but overlap is not semantic equivalence. I left the exact-name check in the trainer unchanged and did not relabel the checkpoint.

The source annotations themselves can be used as box references for the guarded target after current re-confirmation. They do not resolve which detector checkpoint is appropriate for that target.

## Duplicate and holdout findings

- Exact decoded-pixel comparison: **815 of 865** current images are already present in the checkpoint's train/validation image pool (650 in checkpoint train, 165 in checkpoint validation). All 42 historical approved images are among those 815: 35 were in checkpoint train and 7 in checkpoint validation. The historical 30/6/6 detector export split therefore is not an independent holdout for this checkpoint.
- The other **50** current images have no exact decoded-pixel match in the checkpoint pool. They are only *holdout candidates* until humans confirm they show a target display and the split groups are approved. Source category hints are 24 digital and 26 uncertain; there are no confirmed mechanical hints in this subset. V3 statuses: 38 `NO_DETECTION`, 6 `NO_VALID_READING`, 2 `LOW_CONFIDENCE`, 4 `REVIEW_REQUIRED`. Three have a selected 90°/270° rotation.
- The guarded duplicate grouper created 860 groups for 865 images. Three multi-image groups were kept together: `odo_0108`/`odo_0505`; `odo_0177`/`odo_0341`/`odo_0574`/`odo_0575`; and `odo_0309`/`odo_0706`. The 50 exact-unseen candidates span 47 groups; the four-image group remains indivisible. The generated grouping is `human_group_reviewed=false`; its split assignment is not approved.
- `odo_0105.jpg` and `odo_0777.jpg` have different dashboards and readings on visual inspection; the Hamming-6 hash match is not a duplicate. Two additional low-distance false positives were inspected: `odo_0740.jpg` is a blank/featureless frame while `odo_0670.jpg` is a complete dashboard (Hamming 1); `odo_0555.jpg` is a blurred close-up while `odo_0038.jpg` is a different upside-down dial (Hamming 4). They remain separate groups. Perceptual hash is a screening signal, not a label.
- The generic group split currently proposes 21 of the 50 exact-unseen images for holdout, 23 for train, and 6 for validation. This is not approved and must be revised: the 41 historical reference images are all checkpoint-seen, yet the generic split assigns 9 of them to holdout. Keep checkpoint-seen images out of the independent holdout.
- The 22 failed-image batch remains regression-only and has 0 approved mileage labels. It was not added to this detector review run or training candidates.

## Guarded readiness rerun

Read-only dry run after preparing the isolated review run:

```powershell
.\.venv-label\Scripts\python.exe experiments\display_alignment\feedback.py cycle --dry-run --run dataset\train\auto_labels\legacy_reconfirm_v20261224 --trainable models\odometer_round3_best.pt
```

Observed: `approved_examples=0`, `newly_approved=0`, `split_counts=null`, `training_started=false`. Remaining gate blockers:

1. 50 approved examples required; 0 eligible.
2. 20 newly approved examples required; 0 eligible.
3. Duplicate groups have not been human-approved.
4. Class-semantic mismatch (`odometer_digits` vs `odometer_display`) remains an independent trainer/checkpoint blocker.
5. The generic proposed split leaks checkpoint-seen images into holdout and must be revised before approval.

## Exact approval work remaining

The old 42 are not imported or counted as current approvals. If all 41 visible historical references are reviewed again in the guarded UI, those are new guarded approval decisions; the 42nd (`od1.jpg`) is outside this run. A minimal annotation plan is then:

- Reconfirm the 41 reference boxes, distributing checkpoint-seen images between train and validation only.
- Obtain at least 10 approved display boxes from distinct groups among the 50 checkpoint-unseen candidates for a genuinely unseen holdout. Their type and readability must be determined by a human; uncertain hints are not labels.
- This produces at least **51 current guarded approvals** (41 re-confirmations + 10 unseen holdout labels), meeting the 50 total and 20 newly approved minima while allowing 30 train / 10 validation from the checkpoint-seen re-confirmations and 10 independent holdout images. The 10 holdout images must not enter training.
- If any historical reference fails re-review or fewer than 10 unseen candidates show a readable display, add replacements until the same split minima are met. Keep the 22 failure images out of training; any future use as holdout would need a separately documented split and approved labels.

This is an annotation count plan only. It does **not** unlock training from `odometer_round3_best.pt`; a compatible display-window checkpoint or an explicitly approved new initialization is still required. No training gates were relaxed.

## Prioritized queue

`dataset/train/auto_labels/legacy_reconfirm_v20261224/prioritized_annotation_queue.csv` contains:

- 41 legacy display-window references for guarded re-confirmation (34 mechanical, 7 digital; all model-seen).
- 50 exact-unseen display candidates, ordered by missed detection / invalid reading / low-confidence or review status. Their mileage predictions are not included as labels.
- 22 failed images marked `REGRESSION_ONLY_NEVER_TRAIN`, with ground truth left blank.

The existing contact sheet for the failure images remains at `benchmarks/failed_odometer_batch_22/review_contact_sheet.jpg`.

## Next safe command

Open the isolated review run. Its 41 historical boxes are shown as references only; they do not auto-approve:

```powershell
.\.venv-label\Scripts\python.exe experiments\display_alignment\box_review.py --run dataset\train\auto_labels\legacy_reconfirm_v20261224
```

After human box review, run the guarded dry-run again. Do not use `feedback.py approve-groups` until the generated grouping has been checked and revised to keep all checkpoint-seen records out of holdout.
