# od51.jpg detailed targeted analysis

## Current runtime selection

The saved Phase 7A baseline and targeted shadow run select `rotated_180_region`, emit candidate `790918`, and return a null odometer with `redoRequired=true`; decimal placement is ambiguous. In the targeted shadow run the strongest rank-log score for the selected region reading was 1.507, while the clockwise full-frame `816064` ranked 1.363. Other region hypotheses included `190918` at 1.467. These are logs from `choose()` in `analysis/reliability.py` (around lines 117–148); region trials are created in `region_trials()` (around line 321). The ranking score favors strength and repeat/support evidence and does not use visual agreement. Thus the incorrect region hypothesis wins the legacy selection despite the clockwise raw digits being present.

The clockwise numeric OCR box had aspect ratio 1.498 and was rejected by the recovery crop aspect gate (`analysis/reliability.py:470–472`, accepted range `1.7 < ratio < 10`). That rejection prevented a crop-recovery proposal from that box. The full-frame rotated OCR trial still produced `816064`; it was not the selected API candidate.

## Visual verification on the real crop

A focused diagnostic rebuilt the clockwise frame from the saved orientation-1 OCR detections and ran the existing localizer on those pixels. Three proposals linked to `816064`. The tight crop at [`proposal_00.png`](debug_images/od51_clockwise_candidate/proposal_00.png) visibly contains the six-character row `816064` without adjacent speedometer numerals. The source window is 313×96 pixels. This establishes a complete raw-digit window for this proposal; the label’s decimal interpretation remains an evaluation-only reference.

Mechanical template matching on proposal 0 produced `200004`, agreement 2/6, expected-vs-best display similarity 0.632/0.713, segmentation coverage 1.0, and **0 reliable digits**. Digital templates produced `833389`, agreement 1/6, similarities 0.504/0.546, coverage 1.0, and **0 reliable digits**. Every per-cell best/expected margin failed the existing reliability margin; examples include the first cell ranking 2 over 8 by only 0.0298 and the final cell ranking 4 over 9 by 0.0082 (mechanical). The cells are segmented, but generated templates poorly represent the photographed mechanical wheel appearance/curvature, illumination, and final contrasting wheel; several candidate digits have near-tied template similarities. Independent count evidence also reported `count_scores_close` for the tight proposal. The result supports a template/normalization and count-evidence limitation, not a lack of six visible digits in this tight crop.

The wider proposals include more background and segmentation variability; proposal 2 reports incomplete segmentation. Earlier saved all-orientation verification also found zero reliable matches for clockwise `816064` in both families. Detailed arrays and cell masks/templates are in `debug_images/od51_clockwise_candidate/`; previous proposal montages are preserved in `debug_images/od51_prior_localization/`.

## Conclusion

The tight window contains all six digits, but the selected 180-degree region candidate outranks it by legacy strength and does not receive a visual ranking penalty. The visual subsystem cannot reliably compare the mechanical digit shapes: normalized-template alternatives are close, generated fonts differ from the photographed wheels, and the count alternatives are close. Neither decimal-wheel semantics nor the provisional label are proved by template scores. No image-specific change is recommended.
