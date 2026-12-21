# Real seven-segment crop checks

The automated /analyze sweep produced zero windows with enough independent segment geometry. Three supplemental probes used manually isolated crops from existing diagnostics and passed only the requested number of cells to the matcher. The visible crop transcription is recorded separately. The odo_0217 probe covers a three-digit substring and makes no claim about the full display or the intended vehicle reading.

| Image | Visible digits in crop | Adaptive hypothesis | Reliable | Structure |
|---|---|---|---:|---|
| odo_0673.jpg | 808550 | 608700 | 0 | mechanical_or_unresolved |
| od15.jpg | 825550 | 121555 | 0 | mechanical_or_unresolved |
| odo_0217.jpg | 322 | 322 | 3 | seven_segment |

The successful emissive-display crop had separated horizontal and vertical components. The two LCD crops did not independently support the geometry gate under blur, shadow or merged components. The system used unresolved fallback templates for those crops. The crop-only probes do not establish automated digital-display coverage.

[Crop coordinates and full results](real_digital_crop_probes.json)
