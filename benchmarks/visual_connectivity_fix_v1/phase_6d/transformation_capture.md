# Transformation provenance completed

- `analog_deskew.rotate_bound`: optional matrix return captures the actual 2×3 affine (translation included) and output dimensions are directly available from returned image.
- Deskew chain in `analysis/reliability.read_dashboard`: center crop bounds → `rotate_bound(..., return_transform=True)` matrix/inverse → photometric enhancement (geometry-preserving). A subsequent 1.75 resize is retained as metadata; it is **not** the frame used by OCR (`processed` is passed to OCR), so `resize_applied_to_detection_frame=false`. Trial provenance dimensions now use actual processed OCR frame.
- `analysis/cropped_odometer.crop_region`: optional transform return includes actual homography, source/destination quads, and caller diagnostics record dimensions and inverse. Default remains ndarray.
- `analysis/reliability.rectify_candidate`: optional `(warped,matrix,src,dst)` return preserves legacy default.
