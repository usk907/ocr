# Remaining limitations

- Independent count scores are heuristic and uncalibrated; count estimator can be uncertain or wrong under glare, wheel transitions, unusual spacing and clutter.
- Alternative counts are segmented and scored for coverage but are not fully evaluated against all digit templates; no count correction is performed.
- Per-request cache currently reuses count/segmentation, not complete template rankings across cells.
- Candidate comparison artifacts do not prove reference correctness.
- Mechanical decimal and digital decimal localization remain out of scope.
- Memory peak not measured; two requested reference images unavailable.
