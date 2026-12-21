# Remaining limitations

- Candidate-template and digit-cell images are not persisted as debug artifacts; score interpretation remains aggregate.
- Crop-local coordinate transforms are available for crop creation, but complete composed mappings across every region preprocessing variant are not carried through diagnostics.
- Deskew affine is captured, but the 1.75-resized raw array is not the OCR input; metadata explicitly marks this distinction.
- Visual decimal-wheel confirmation and independent digit-count recovery remain out of scope.
- `od7.webp` and `odo1.jfif` unavailable.
- Peak memory and AWS performance unmeasured.
