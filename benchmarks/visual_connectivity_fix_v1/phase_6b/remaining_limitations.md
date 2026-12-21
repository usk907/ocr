# Remaining limitations

- Localization is frame-local; callers must provide detections in the coordinates of the image passed. Phase 6C is still needed to route each trial’s corresponding frame.
- Reading direction is not inferred from geometry alone.
- Rejected proposal reasons are not surfaced as structured diagnostics for every candidate; CSV lists accepted proposals and identifiable prefilter rejections.
- Perspective matrix is exported for localizer rectification. Matrices from reliability recovery, `rotate_bound`, and cropped recovery are still discarded at the source locations cited in `coordinate_transformations.md`.
- od51 localization shows possible six-digit visual content but does not verify decimal placement or prove the complete mechanical window independently.
- API output was compared against prior audit mode-0 readings/pass/redo; complete response equality cannot be established from the saved baseline because it did not persist every semantic field.
- No AWS compatibility claim is made.
