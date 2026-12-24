# Display alignment pilot

Run the read-only annotation audit with `.venv\Scripts\python.exe -B experiments/display_alignment/audit.py`.
Each invocation creates a new version under `training/display_alignment`, with source fingerprints, approved manifest, audit, and relabel queue. Proposals, backup copies and synthetic demonstration databases are not training sources.

The initial audit found 43 unique approved images, all with axis-aligned boxes and no exact saved corner transform. The Studio database contains zero images. A box plus rotation is insufficient to recover a perspective quadrilateral. No training or test evaluation is permitted with these labels. Review overlays show existing boxes, not inferred corners.

For each positive sample, a human must identify the complete display's TL, TR, BR, BL as viewed in its corrected reading orientation and explicitly approve that ordered quad. These vertex identities must stay attached to their points under every image transform; never reorder transformed vertices by image-coordinate x/y or minimum x+y. For a display rotated 180 degrees, corrected TL can be image-space bottom-right. Cyclic polygon validation alone does not establish reading orientation. Raw pre-EXIF Studio coordinates and EXIF-transposed annotator coordinates must be converted explicitly.

After labels are approved: verify image hashes, group exact duplicates plus perceptual matches and declared vehicle/dashboard/correlation groups, manually review group membership, and freeze train/validation/test assignments before augmentation. Reserve test for the final approved evaluation; pilot uses training and validation only. Never split crops or augmented siblings independently.

Proposed pilot architecture: lightweight four-keypoint pose detector, semantic order TL/TR/BR/BL, one display class. Train arbitrary continuous rotations over the full circle, moderate perspective, blur and brightness augmentations with no flips. Preserve labels through each homography and reject clipped or degenerate targets. Derive rotation from the directed TL-to-TR edge and rectify with the ordered quad. Export a separate CPU ONNX artifact only after pilot review.

Pilot deliverables require overlays of predicted versus approved corners and rectified crops. Evaluation must report detection rate at a declared polygon-IoU threshold, missed detections separately, corner error in pixels and normalized by display diagonal, circular angle error, unchanged OCR recognizer exact-reading and decimal accuracy before/after, with misses included in end-to-end denominators. OCR references must themselves be human-approved; absent references mean accuracy is unavailable. Record CPU warm/cold latency, model bytes, config, seed, manifest, group assignments, checkpoints and logs. Geometry-only or synthetic results cannot establish OCR improvement.

Full training remains gated by the user's requested pilot overlay review. Production code, API, recognizer and existing weights are outside this experiment.
