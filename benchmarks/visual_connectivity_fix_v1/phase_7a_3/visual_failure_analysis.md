# Failure patterns and interpretation

[Targeted results](targeted_results_comparison.csv) cover all 54 remaining failures and the three recovered cases. Each row includes the observed stage, response, adaptive window count and reliability. False acceptance takes precedence over count and decimal categories in the stage column. The [display profiles](display_characterization.csv) preserve orientation, crop geometry, decimal evidence and independent count. The [digit scores](digit_similarity_results.csv) preserve comparison evidence for all ten hypotheses.

| Observed pattern | Evidence and limits |
|---|---|
| Truncated or misplaced window | The full clockwise od51 strip includes six digits. Its region crop cuts into the first wheel. One odo_0674 proposal contains 8550 and another includes clutter ahead of the digits. These windows fail before an identity comparison can verify the whole reading. |
| Unrelated markings | An od44 box includes a speedometer marking on the left. ODO VIK 040 includes a clock-like 10 17 PM candidate. The odo_0217 diagnostics show instrument markings 12 13 in some proposals alongside other windows. |
| Foreground polarity | The light exterior margins of the earlier od51 crop confused polarity. A physical panel proposal recovers five light-on-dark cells and a dark-on-light end wheel. Background texture remains visible in the terminal wheel mask. |
| Segmentation and contours | Od51 retains a weak 6/5 separation after polarity is corrected. Its fifth cell includes texture near a wheel boundary. LCD crops from od15 and odo_0673 contain weak or joined strokes after thresholding, and the adaptive geometry check abstained. |
| Perspective, wheel arc and transitions | Odo_0764 shows glare and adjacent glyphs on wheel bands. The adaptive engine reports consecutive candidates only when both parts are visible. Arc and height-slope measurements are image proxies. Wheel curvature and residual camera distortion remain unknown when the crop lacks evidence. |
| Template and metric mismatch | On od51, the visible 1 and 0 separate from alternatives. Its 8 and end 4 rank first but lack margin. The catalog sheet shows real templates with edge texture and weak strokes. The images do not establish that any unreviewed failure is caused by font alone. |
| Decimal placement | Three of the four saved false acceptances have the same raw digits as the stored fractional reference. The independent count and decimal outputs are recorded where recovery produced a linked window. |
| Missing visual evidence | 12 of 57 requests yielded no completed adaptive comparison. Blank readings and missing or mismatched localization links limit coverage. Some selected trials had no linked window even when another trial exposed one. |

The matched-count comparison covers 83 evaluated cells in 15 selected trial windows. Three adaptive cells qualified and agreed with the saved digit. Legacy results had matching lengths in 13 of those windows, covering 74 positions. One legacy position qualified and disagreed with the saved digit. These are developer-set observations with provisional labels and sometimes imperfect physical alignment.

[Crop review first sheet](debug_images/crop_review_0.jpg) · [Additional crops](debug_images/crop_review_1.jpg) · [Final runtime debug windows](debug_images/final/) · [Controlled real digital probes](digital_reconstruction_validation.md)

