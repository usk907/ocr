# Files and backups

Original SHA-256 hashes and source copies are in [the backup manifest](../../../backups/phase_7a_3_20261216_142506/backup_manifest.txt).

| File | Change |
|---|---|
| [main.py](../../../main.py#L366) | Hashes original request bytes for adaptive shadow verification and resets the request context on exit. |
| [analysis/visual_pipeline.py](../../../analysis/visual_pipeline.py) | Calls adaptive diagnostics for existing candidate windows, reuses the request cache and records each debug window separately. |
| [analysis/digit_segmentation.py](../../../analysis/digit_segmentation.py#L322) | Adds isotropic normalization, retention of disconnected strokes and foreground, contrast and segment measurements. |
| [analysis/digit_templates.py](../../../analysis/digit_templates.py#L298) | Loads bounded real digit assets with source and label filters. |
| [analysis/display_reconstruction.py](../../../analysis/display_reconstruction.py#L328) | Renders curved glyphs, parameterized segments and complete displays using observed pitch and polarity. |
| [analysis/adaptive_reconstruction.py](../../../analysis/adaptive_reconstruction.py) | Characterizes physical panels, compares competing hypotheses and measures full rows. New file. |
| [analysis/template_data](../../../analysis/template_data/) | Cropped template assets and source enrollment manifest. New files. |
| [tests/test_adaptive_reconstruction.py](../../../tests/test_adaptive_reconstruction.py) | Thirteen tests for the catalog, normalization, reconstruction, comparison, caching and shadow isolation. New file. |

The phase directory includes the annotation and enrollment CSVs, catalog builder, targeted runner and summarizer. The existing independent count and decimal checks remain available alongside adaptive results in the same structured shadow record.

