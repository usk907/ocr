# Phase 7A executive summary

## Result

**Phase 7B readiness: NOT READY.** There is no untouched, independently labeled held-out set. Visual measurements are shadow diagnostics, and the logs do not contain enough structured evidence to establish discrimination reliability or an offline ranking improvement. Production ranking and API behavior were not changed.

## Dataset and accuracy

The sweep covered 878 images (82 customer faulty and 796 raw collection) in baseline and shadow mode. Of 107 labeled filename matches, exact numeric accuracy was 50/107 (46.7%); raw digit-string exact was 50/107; digit count matched 64/107; decimal character position matched 65/93 nonblank predictions (visual decimal verification itself was not measurable). The 43 customer labels are provisional (`manual_verification=False`); the 64 validation labels lack independent verification provenance. These counts combine prior-use labels and are not an independent test set.

Customer faulty subset: 22/43 exact (51.2%). Prior validation subset: 28/64 (43.8%). Simulated Java-compatible acceptance proxy: 14/107 accepted (13.1% coverage); 9/14 correct accepted (64.3% precision), with 5 incorrect accepted. This is a local approximation using redo false, odometer present, requiresReview false; no Java integration test ran.

## Shadow regression

Semantic response comparison excluding `processingTimeSec`: 0 mismatches across 878 paired images. One exception occurred in each mode for `od7.jpg` (`dataset\faulty_odo\od7.jpg`); the row is preserved and both paired results match.

## Performance

Observed one-pass wall latency mean/median/P90/P95/max: baseline 1.628/1.669/2.364/2.558/3.246s; shadow 1.730/1.729/2.483/2.608/3.314s. These are single sweep observations, not repeated cold/warm trials.

## Validation

See `performance_report.md`, `memory_report.md`, `remaining_limitations.md`, and `phase_7b_readiness.md`. Existing regression suite execution is recorded after completion.
