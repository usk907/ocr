# Remaining limitations

- The 57 labels are provisional or previously recorded; od51/od7 output matches are not independent truth.
- Four incorrect automatic acceptances remain in the targeted group. No ranking function or acceptance rule was changed.
- Only three of 57 targeted label mismatches became exact numeric matches. The fix improves a specific reusable rotated-box geometry path and Unicode robustness; it is not a complete correction for the 23 count mismatches or 13 same-count recognition errors.
- The visual template subsystem still reports no reliable digit matches on od51 despite the now-useful localized crop. This work did not improve template-bank accuracy, digit recognition, or decimal confidence.
- `odo_0160.jpg` still lacks decimal placement; `ODO V 22.jpg` still lacks its final digit/decimal; `odo_0503.jpg` remains integer-only. More cases need reviewed image geometry and independently verified labels.
- 50/50 regression safeguard covers only the previously correct labeled set, not the unlabeled 771 images or AWS.
