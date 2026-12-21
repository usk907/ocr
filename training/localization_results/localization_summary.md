# Localization summary

- Source images present and processed: 781 (the remaining 97 annotation entries have no matching original image).
- Unique SHA-256 images processed: 781; batches: 16, with a maximum batch size of 50.
- Mechanical localized: 0; digital localized: 0; strong: 0; uncertain: 0; failed: 781.
- Images requiring manual correction or localization setup: 781. All annotations remain unapproved.
- Average processing time: unavailable. The script was resumed after aggregation failed; its summary timer then covered a no-op aggregation, so that timing is not a valid per-image measurement.

Localization could not run: RapidOCR is not installed in the OCR virtual environment. Existing saved diagnostic crops and OCR windows lack valid transforms to original-image coordinates. The workflow deliberately did not invent coordinates. Failure previews show original filename, unknown type, and a red failure indicator.

The workspace currently contains 781 original images although annotations.json has 878 records. Records for missing originals were preserved unchanged.
