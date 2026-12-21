# Phase 7A.3 adaptive visual reconstruction

Enable diagnostic comparison by setting both `OCR_VISUAL_SHADOW=1` and `OCR_VISUAL_ADAPTIVE=1`. The matcher uses the observed cell geometry, polarity and contrast to rank competing identities, draw full sequences and report per-method scores. Independent count and decimal evidence remain in the same shadow records. Ranking, confidence, review, redo and the API use the existing OCR decision path.

- Ran 54 remaining failed cases and the three 7A.2 recoveries. 57/57 returned HTTP 200 and 57/57 matched the saved API response excluding processing time. Four simulated false acceptances persist.
- Adaptive diagnostics completed for 175 distinct windows across 45 requests, with 0 windows supporting seven-segment geometry and 58 ambiguous cell transitions. Detected 0 adaptive errors.
- On 83 comparable cells in the first selected-trial window with a matching cell count, 3 met the diagnostic reliability gate, with 3 agreeing with the saved digit and 0 disagreeing. This proxy assumes physical correspondence and provisional labels and includes mislocalized windows. Similarity scores are not calibrated probabilities.
- The blind od51 probe identified 2 of six cells reliably. The actual crop and each candidate's scores are available in the detailed report.

[Runtime comparison](targeted_results_comparison.csv) · [Per-method evaluation](similarity_method_comparison.csv) · [Display characteristics](display_characterization.csv) · [od51](od51_detailed_analysis.md) · [Resources](resource_consumption.md)
