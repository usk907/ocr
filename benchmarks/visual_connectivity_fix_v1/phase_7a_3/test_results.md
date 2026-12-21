# Phase 7A.3 validation

- Full local regression suite passed all 156 tests, including the previous 143 and 13 new tests. [Unit test log](unittest.log)
- Syntax parsing passed for all 10 modified or new Python files, including the three phase scripts.
- All 54 failed cases and all three Phase 7A.2 recoveries returned HTTP 200 and matched the saved response excluding processing time.
- The six paired legacy-shadow and adaptive-shadow calls matched response semantics. The separate shadow-off probe produced zero visual diagnostics with the adaptive flag enabled. [Latency and semantics](latency_comparison.csv)
- The final 57-request run logged zero adaptive exceptions. The request budget declined eight candidate-family diagnostics after reaching the distinct-window cap.
- Supplemental digital probes used saved Phase 7A.2 crops. The full 878-image benchmark and the earlier 50-image safeguard were outside this run.

