# Remaining limitations

- Region/cropped and deskew trials are not integrated; selected region winners explicitly skip.
- Adaptive-frame exact pixel identity is not reconstructed for a selected adaptive trial because this phase limits production shadow execution to full-family trials.
- A resolved orientation does not establish reading direction correctness.
- Decimal wheel placement remains unverified by visual similarity.
- Visual candidate diagnostics remain internal logs/return values and are not added to API responses.
- Local timing is noisy; no AWS or memory compatibility claim.
