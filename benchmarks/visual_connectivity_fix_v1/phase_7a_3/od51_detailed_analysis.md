# od51 clockwise reconstruction

The 7A.2 full clockwise crop contains six digits. The region crop clips the far left of the first wheel. The blind probe used six placeholder digits to request six cells. The matcher ranked all ten identities per cell before the visible digits were compared. Same source and acquisition cohort templates were excluded.

The full crop produced `815094` with 2 reliable cells. The API recovered reading was `81606.4` and saved response semantics matched. The rightmost wheel has opposite polarity. The independent decimal diagnostics are in the request record.

| Position | Visible | Visual best | Visible score | Best other | Best vs second margin | Reliable |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 8 | 8 | 0.775 | 5 (0.735) | 0.040 | False |
| 2 | 1 | 1 | 0.918 | 7 (0.478) | 0.440 | True |
| 3 | 6 | 5 | 0.769 | 5 (0.784) | 0.004 | False |
| 4 | 0 | 0 | 0.869 | 9 (0.770) | 0.100 | True |
| 5 | 6 | 9 | 0.510 | 9 (0.549) | 0.015 | False |
| 6 | 4 | 4 | 0.627 | 6 (0.595) | 0.033 | False |

[Source and mask crops](debug_images/od51_blind_reference/) · [Per-digit hypotheses](od51_blind_verification.json)
