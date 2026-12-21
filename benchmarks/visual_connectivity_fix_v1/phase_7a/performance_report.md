# Performance report

Single full sweep of 878 images per mode; wall-time samples include each local `/analyze` call and file/serialization overhead. No repeated cold/warm subset was performed. Values in seconds (n, mean, median, P90, P95, max):

| Mode | Wall latency | API-reported latency |
|---|---|---|
| Baseline | 878, 1.628, 1.669, 2.364, 2.558, 3.246 | 877, 1.620, 1.660, 2.356, 2.549, 3.239 |
| Shadow | 878, 1.730, 1.729, 2.483, 2.608, 3.314 | 877, 1.723, 1.722, 2.476, 2.601, 3.308 |

Captured visual logs provide per-trial localization/verification timing fields where emitted; they omit phase-wide aggregation and skip paths are not uniformly instrumented. Separate localization, digit-count, segmentation, template and decimal timing, cache hit rate and budget exhaustion frequencies are therefore unreported. This is not repeated-sample or AWS performance evidence.
