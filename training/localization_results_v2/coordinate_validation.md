# Coordinate validation

- All OCR for the pilot used the original image or exact 90/180/270-degree OpenCV rotations. Quarter-turn transforms from `analysis.odometer_localization.rotation_matrix` were inverted using `inverse_transform_points`; no resize, deskew, or perspective transform was applied.
- Resulting axis-aligned boxes were checked against the original width and height. This validates coordinate mapping and bounds, not semantic correctness.
- Added 2 coordinate round-trip unit tests covering all four corners and an interior fractional point across all quarter-turn rotations; both passed.
- Annotation canvas pointer coordinates now map back through the inverse visual rotation before box edits save in original-image coordinates.
- Source inventory after restoration: 878 annotation entries; missing files: 0; SHA-256 mismatches: 0.
