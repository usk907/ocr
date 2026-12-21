# od51.jpg final targeted result

The updated API selects `rotated_90_cw_region` and emits `81606.4` (medium confidence, review required, redo false). The source string `816064` is preserved as six digits; the tenths interpretation arises from the existing analog wheel parser applied to a rectified crop, not from a hardcoded reading or image-specific rule.

`rectify_candidate()` now normalizes the OCR quadrilateral's long vertical axis before its ratio gate. That enables bounded crop proposals from the clockwise trial; region OCR returns `816064` on the tight and first padded proposals, and the existing region parser identifies the contrasting final wheel. The correct region trial then ranks above the 180-degree `790918` hypothesis. The score function itself was not changed.

The crop and mask evidence from the targeted run is in [`debug_images/shadow_od51/rotated_90_cw/`](debug_images/shadow_od51/rotated_90_cw/), and the directly localized six-digit strip is in [`debug_images/od51_clockwise_candidate/proposal_00.png`](debug_images/od51_clockwise_candidate/proposal_00.png). The saved template comparison remains uncertain with zero reliable digit matches; this fix restores useful geometry and OCR region recovery, not reliable template classification. Label `81606.4` is still provisional.
