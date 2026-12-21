# Phase 7B readiness: NOT READY

The required evidence for production ranking is absent: no independently labeled untouched test set; visual outputs lack reliable per-digit reference alignment, candidate-level structured scores and representative verified negatives; and no frozen offline ranking experiment can be evaluated honestly. Current captured result fragments often report `incomplete_segmentation` with no visual reading.

Before reconsideration: build an independently double-reviewed, grouped held-out label set; persist structured candidate and per-digit evidence with image/frame provenance; validate localization completeness and segmentation against reviewed regions; compare correct vs incorrect visual score distributions; measure repeated performance and memory; freeze any rule on development data; then evaluate once on held-out data. Keep shadow-only until the held-out experiment shows useful precision and no unacceptable increase in false acceptance.
