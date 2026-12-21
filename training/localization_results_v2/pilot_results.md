# 10-image localization pilot

- Processed: 10; strong: 0; uncertain: 10; failed: 0.
- Average OCR and localization time: 1.584s per image (10 timed images).
- Coordinate mapping: direct original frame or exact cv2 quarter-turn inverse homography; boxes checked against source dimensions.
- Scores are uncalibrated ranking evidence. All proposals provisional and not approved.
- Candidate token text is retained only as audit evidence and was not written into reading/raw-digit/decimal fields.

Review marked previews before expanding to the 50-image pilot.

## Review gate

Preview review found that several selected OCR boxes include speedometer markings or only part of a multi-digit display. Although the mapped coordinates are in bounds, semantic localization did not pass. Accepted usable boxes: 0; all 10 remain uncertain and unapproved. The 50-image expansion was intentionally not run because the initial pilot still fails the requested localization review gate.
