# False automatic acceptance after targeted fixes

The simulated predicate is unchanged: redo false, odometer value present, requiresReview false. Four outputs remain accepted despite disagreement with their saved label; labels are not independent ground truth.

| Image | Expected label | Current output | Confidence / level | Trial |
|---|---:|---:|---|---|
| `od1.jpg` | 15121.4 | 161214 | 0.94 / high | original_region |
| `odo_0139.jpg` | 60452.1 | 60452 | 0.97 / high | original_region |
| `odo_0309.jpg` | 44521.1 | 44521 | 0.952 / high | original |
| `odo_0504.jpg` | 39221.1 | 39221 | 0.97 / high | original_night_lift |

The set decreased from 5 to 4 false accepted cases. `odo_0159.jpg` now emits `15926.1` and is marked review required, so it is not automatically accepted. No Java satisfaction test was run.
