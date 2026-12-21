# Legacy odometer OCR reliability review

**Hold deployment.** Customer exact extraction reached 21/43 (48.84%), below the 95% target. Verified incorrect high-confidence returns fell from 23 to 0. Only 2 correct customer totals would pass TrackerPal without review. On the separate validation split, correct automatic results changed from 27 to 6. That loss of automation is a material regression.

## Results by dataset

A contains the customer failures. B is the approved 128-image substitute. C contains the two available photo references.

| dataset | stage | n | verified | exact | accuracy_pct | wrong | verified_blank | blank | false_high | rejected | decimal_error | missing_tenths | regressed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | baseline | 82 | 43 | 4 | 9.3 | 30 | 9 | 23 | 23 | 2 | 1 | 0 | 0 |
| A | final | 82 | 43 | 21 | 48.84 | 14 | 8 | 23 | 0 | 0 | 0 | 1 | 0 |
| B | baseline | 128 | 64 | 28 | 43.75 | 33 | 3 | 24 | 31 | 1 | 3 | 17 | 0 |
| B | final | 128 | 64 | 26 | 40.62 | 30 | 8 | 33 | 2 | 1 | 2 | 16 | 6 |
| C | baseline | 2 | 2 | 2 | 100.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C | final | 2 | 2 | 2 | 100.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| dataset | stage | review | review_pct | redo | redo_pct | satisfied | exact_satisfied | false_satisfied | unreadable | unreadable_redo | unreadable_satisfied | exceptions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | baseline | 20 | 24.39 | 22 | 26.83 | 39 | 0 | 23 | 5 | 4 | 1 | 0 |
| A | final | 57 | 69.51 | 21 | 25.61 | 2 | 2 | 0 | 5 | 4 | 0 | 0 |
| B | baseline | 8 | 6.25 | 24 | 18.75 | 96 | 27 | 31 | 18 | 17 | 1 | 0 |
| B | final | 86 | 67.19 | 33 | 25.78 | 9 | 6 | 2 | 18 | 18 | 0 | 0 |
| C | baseline | 0 | 0.0 | 0 | 0.0 | 2 | 2 | 0 | 0 | 0 | 0 | 0 |
| C | final | 0 | 0.0 | 0 | 0.0 | 2 | 2 | 0 | 0 | 0 | 0 | 0 |

- Exact compares the extracted odometer numerically, ignoring leading zeros and requiring tenths. All labeled rows are clearly readable. Accuracy includes blanks in that denominator. Verified exact returns across all requests changed from 4/82 (4.9%) to 21/82 (25.6%) on A, 28/128 (21.9%) to 26/128 (20.3%) on B and 2/2 (100.0%) to 2/2 (100.0%) on C. These are minimum known yields. Unlabeled returns have unknown correctness.
- Wrong and false high require a reference. False high uses the returned odometer level. Blank counts every missing total, including trip-only responses. Redo and review percentages use all requests. Review counts only returned odometers carrying requiresReview. Rejected counts a correct odometer in candidateParameters withheld by redo. Decimal error counts an exact factor-of-ten shift. Missing tenths separately counts a returned integer equal to the whole part of a fractional reference. Combined digit errors can evade both measures.
- TrackerPal OdometerOcrService.java, lines 138–190 in trackerpal/src/main/java/com/newtel/abt/service, checks redo false, an available odometer and review false. Satisfaction is modeled from the Python response. Java was inspected and left unchanged. No live integration run occurred. A reviewed exact value counts for extraction but does not satisfy this check.
- A includes 43 clear, 34 partial and five unreadable or missing totals. A3 and A4 share bytes and have no reference. Both requests count for load and status, neither for accuracy. B has 64 clear, 46 unverified and 18 unreadable. Across 212 requests there are 211 SHA-256 hashes with no cross-set byte matches. Similar shots of the same dashboard remain correlated, including B54 and B117. No pooled accuracy is claimed. A rotation-aware 63-bit perceptual hash screen flagged A3/A4, B54/B117 and B56/B119 within eight bits, with no cross-set flags. This heuristic can miss related photos. Removing the second image in each flagged pair leaves A accuracy unchanged. B then changes from 28/63 to 26/63, with 2 final false highs. See [similarity flags](similarity_flags.csv).
- A uses the existing visual labels. Eleven development cases and subsequent full A inspection informed changes. Among the other 32 clear cases, 10 were exact. A is a selected diagnostic sample. B uses the archived annotation manifest validation split from the 796 raw images. The 121-image list could not be recovered, so performance on that specific set remains unknown. The validation labels were read visually from images and enlarged regions separately from scoring. B outcomes were examined after the final code freeze. No second human adjudication or vehicle records were available. Treat the visual references as provisional.
- The two C files, odo4.png and odo_0415.jpg, were visually checked at 8429.5 and 27722.4. Both remain high confidence. The unavailable odo1.jfif has synthetic 144969 wheel coverage only.

## Errors and operational risk

Previously exact extractions lost on A — none. On B — odo_0166.jpg, odo_0168.jpg, odo_0171.jpg, odo_0217.jpg, odo_0275.jpg, odo_0674.jpg. On C — none.

B files losing a previously correct automatic acceptance, including newly reviewed exact returns — odo_0048.jpg, odo_0149.jpg, odo_0166.jpg, odo_0167.jpg, odo_0168.jpg, odo_0171.jpg, odo_0217.jpg, odo_0275.jpg, odo_0282.jpg, odo_0283.jpg, odo_0349.jpg, odo_0428.jpg, odo_0451.jpg, odo_0472.jpg, odo_0547.jpg, odo_0568.jpg, odo_0615.jpg, odo_0667.jpg, odo_0674.jpg, odo_0680.jpg, odo_0682.jpg.

Wrong high-confidence files on A — none. On B — odo_0139.jpg, odo_0309.jpg. Unverified automatic acceptances by ID on A — none. On B — 8.

A wrong IDs — 1, 5, 6, 12, 13, 27, 41, 42, 46, 48, 55, 63, 74, 77. Clear blanks — 19, 21, 26, 37, 45, 53, 66, 82. Unreadable cases without redo — 60.

Incomplete boxes can omit a leading digit (A5). A12 favors a short secondary row. A27 merges a dial mark and misses the contrasting wheel. A misplaced scale digit can survive even with strong recognizer agreement. On B, narrow dark tenths on a light cell can disappear from otherwise legible totals. A unit or dial context still cannot guarantee completeness. Priority follow-up is to localize both ends of the display, separate total and trip rows and validate the rightmost cell independently. Recheck on new vehicle-disjoint labels before relaxing review or releasing.

[All comparisons](before_after_comparison.csv) includes hashes, per-request status, candidate values, alternative readings and debug paths. [Review queue](remaining_failures.csv) lists all cases except verified exact automatic successes, including correct reviewed totals and unknowns. The weakest dimension is a diagnostic indicator. Selected-pass debug images use green for a selected box and orange for other detections. Crop coordinates are local. Raw detections and evidence are in batch_results.jsonl, regression_results.jsonl and reference_results.jsonl.

Both remaining B false highs have a correctly located decimal wheel but a wrong final digit. The selected passes read 604520 and 445210, yielding 60452.0 and 44521.0 where the photos show 60452.1 and 44521.1. The missing_tenths measure captures this numerical loss even when OCR substituted zero. Six B regressions include four wrong reviewed totals and two blanks.

| ID | file | expected | before | after | outcome | action |
| --- | --- | --- | --- | --- | --- | --- |
| 20 | odo_0139.jpg | 60452.1 | 60452 | 60452 | wrong | satisfied |
| 30 | odo_0166.jpg | 58645 | 58645 | 58649 | wrong | review |
| 32 | odo_0168.jpg | 58715 | 58715 | 80110 | wrong | review |
| 34 | odo_0171.jpg | 157622 | 157622 | blank | blank | redo |
| 39 | odo_0217.jpg | 1322 | 1322 | 1213 | wrong | review |
| 47 | odo_0275.jpg | 055757 | 55757 | blank | blank | redo |
| 54 | odo_0309.jpg | 44521.1 | 44521 | 44521 | wrong | satisfied |
| 112 | odo_0674.jpg | 055816 | 55816 | 81855 | wrong | review |

## Every clear customer case

| ID | file | expected | before | after | outcome | action |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | od1.jpg | 15121.4 | 16121.4 | 161214 | wrong | review |
| 2 | od11.jpg | 23892.7 | 2392 | 23892.7 | exact | review |
| 5 | od13.jpg | 24914 | 4914 | 4914 | wrong | review |
| 6 | od15.jpg | 055528 | 8255 | 825550 | wrong | review |
| 7 | od16.jpg | 43520.9 | 81090 | 43520.9 | exact | review |
| 12 | od32.jpg | 31794.9 | 51794.9 | 114 | wrong | review |
| 13 | od36.jpg | 31593.4 | blank | 31593 | wrong | review |
| 14 | od37.jpg | 41291.3 | 60708 | 41291.3 | exact | review |
| 15 | od39.jpg | 104648 | 806 | 104648 | exact | review |
| 19 | od44.jpg | 90365.7 | blank | blank | blank | redo |
| 21 | od51.jpg | 81606.4 | 7909 | blank | blank | redo |
| 26 | od7.jpg | 60844.8 | blank | blank | blank | redo |
| 27 | od70.jpg | 55261.8 | 255261 | 255261 | wrong | review |
| 30 | od80.jpg | 18455.5 | 8455 | 18455.5 | exact | review |
| 32 | od86...jpg | 197305 | 187305 | 197305 | exact | review |
| 34 | od89.jpg | 38591.3 | 38591.3 | 38591.3 | exact | review |
| 37 | od92.jpg | 035904 | 5070 | blank | blank | redo |
| 39 | od98.jpg | 100372 | 41124 | 100372 | exact | review |
| 41 | ODO V 1.jpg | 14257.4 | 6080 | 14251.7 | wrong | review |
| 42 | ODO V 10.jpg | 65165 | 80100 | 80010 | wrong | review |
| 44 | ODO V 14.jpg | 39009.4 | 390094 | 39009.4 | exact | review |
| 45 | ODO V 15.jpg | 12571.4 | blank | blank | blank | no total |
| 46 | ODO V 17.jpg | 035904 | 9590 | 6560 | wrong | review |
| 48 | ODO V 22.jpg | 29675.1 | 4100 | 429675 | wrong | review |
| 52 | ODO V 31.jpg | 20320 | 20320 | 20320 | exact | review |
| 53 | ODO V 32.jpg | 679 | 1540 | blank | blank | redo |
| 54 | ODO V 33.jpg | 035916 | blank | 35916 | exact | review |
| 55 | ODO V 37.jpg | 114187 | 14187 | 14187 | wrong | review |
| 57 | ODO V 44.jpg | 36970 | blank | 36970 | exact | review |
| 58 | ODO V 45.jpg | 13145 | 13145 | 13145 | exact | review |
| 59 | ODO V 47.jpg | 58505.1 | 89238 | 58505.1 | exact | review |
| 62 | ODO V 5.jpg | 177127 | 77127 | 177127 | exact | review |
| 63 | ODO V 6.jpg | 227080 | 27080 | 27080 | wrong | review |
| 65 | ODO VIK 012.jpg | 24940 | 24940 | 24940 | exact | review |
| 66 | ODO VIK 015.jpg | 172159 | 2159 | blank | blank | redo |
| 67 | ODO VIK 016.jpg | 02781.5 | blank | 2781.5 | exact | satisfied |
| 68 | ODO VIK 017.jpg | 100372 | blank | 100372 | exact | review |
| 71 | ODO VIK 028.jpg | 54443 | blank | 54443 | exact | satisfied |
| 73 | odo vik 033.jpg | 104709 | 1047 | 104709 | exact | review |
| 74 | ODO VIK 036.jpg | 71548.5 | 715488 | 715486 | wrong | review |
| 77 | ODO VIK 040.jpg | 11773 | 1773 | 1773 | wrong | review |
| 80 | ODO VIK 047.jpg | 13140 | 1340 | 13140 | exact | review |
| 82 | ODO VIK 08.jpg | 56911.1 | 25691 | blank | blank | redo |

## Runtime and memory

| dataset | stage | mean | median | p95 | maximum | peak_MiB |
| --- | --- | --- | --- | --- | --- | --- |
| A | baseline | 2.907 | 3.465 | 5.009 | 8.599 | — |
| A | final | 1.83 | 1.821 | 2.729 | 3.254 | 527.2 |
| B | baseline | 2.104 | 1.014 | 6.891 | 9.043 | 571.2 |
| B | final | 1.627 | 1.7 | 2.486 | 2.952 | 579.0 |
| C | baseline | 0.828 | 0.828 | 0.902 | 0.902 | 309.8 |
| C | final | 0.989 | 0.989 | 1.132 | 1.132 | 325.6 |

Times are handler seconds with nearest-rank P95. bench.py invokes the async legacy handler with uploads in a single Windows Python 3.14 process. No network, transport authentication or cold model startup is included. A baseline comes from the instrumented investigation. B and C baseline use the source snapshot. Profiling, competing local jobs and retained debug buffers affect comparison. Peak is the cumulative Windows process working-set high-water mark through each group, measured with benchmark-only psutil. The final order was C, A, B. A baseline peak was unavailable. These figures cannot establish headroom under concurrent load on the 1 GB, 2 vCPU Python 3.11 AWS host.

## Root causes and changes

1. The original selector could favor clocks, merged ticks, printed codes or a trip. parsers/odometer.py now filters candidates before ranking, reusing dashboard geometry and reading parsing. Label alignment, row location, scale sequences, unit context and box quality influence selection. Bare decimals remain conservative because trips also use decimals.
2. main.py routes legacy odometer calls through analysis/reliability.py. The original score could reward a confident fragment over a complete read. The new selector weighs confidence, box shape, digit count, label context, clipping, wheel evidence and repeated readings. It tests quarter turns and upside-down orientation with early exits, conditional lighting enhancement and one estimated central deskew. Full-frame enhancements count with the original for support. Orientations give a small ranking hint. Crop variants share one vote. All passes still share an OCR model.
3. A missed or truncated line can survive full-frame detection. Up to three line or km-anchored windows use original pixels when retained up to four megapixels, otherwise resized input. Enlarged color, grayscale CLAHE and low-contrast Otsu variants go directly to the existing recognizer. A conditional polarity retry requires matching six-digit reads, prefix support and wheel evidence. No invented digit padding.
4. The prior mechanical test could reject integer LCDs and miss off-center tenths. Image polarity, labels and dial context now gate the existing wheel logic. A contrasting end cell inside a marker window can provisionally resolve an ambiguous wheel under review. There is no blanket decimal shift.
5. Digit recognition, display, selection, completeness, placement and agreement constrain confidence independently. Competing readings and uncertain ends trigger review. The existing response builder retains redo and candidate handling. These are heuristic scores without probability calibration. The API schema, V2 route, Java, infrastructure and runtime dependencies remain unchanged.

## Incremental checks

| stage | exact | wrong | blank | false_high | regressed | mean | median | p95 | maximum | peak_MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 4 | 6 | 1 | 5 | 0 | 3.318 | 4.098 | 4.862 | 4.862 | — |
| s1 | 5 | 5 | 1 | 3 | 1 | 6.031 | 8.263 | 10.31 | 10.31 | 579.3 |
| s2 | 6 | 4 | 1 | 3 | 1 | 3.447 | 3.577 | 5.546 | 5.546 | 401.5 |
| s3 | 6 | 2 | 3 | 1 | 0 | 1.75 | 1.528 | 2.597 | 2.597 | 400.9 |
| s4 | 10 | 1 | 0 | 1 | 0 | 1.876 | 1.668 | 2.868 | 2.868 | 394.7 |
| s5 | 10 | 1 | 0 | 0 | 0 | 1.688 | 1.578 | 2.567 | 2.567 | 393.4 |
| s5b | 11 | 0 | 0 | 0 | 0 | 1.643 | 1.563 | 2.508 | 2.508 | 395.2 |
| s6 | 11 | 0 | 0 | 0 | 0 | 3.636 | 3.145 | 5.703 | 5.703 | 397.2 |

Development IDs were 7, 14, 15, 34, 44, 52, 54, 58, 59, 65 and 80. Stage regressions compare with the prior stage. Main regressions compare with baseline. [Performance CSV](performance_comparison.csv) also retains C stage results and the first full trial.

- Original 93 tests passed. Eligibility s1 passed 96. Removing magnitude preference lost A58 to a shorter competing number. Cross-pass comparison s2 restored it and passed 97. On A34, dial scoring favored an incorrect tenths variant.
- Crop recognition s3 passed 98. Ambiguous placement withheld some complete strings. Wheel gating and scoring s4 restored A34 and resolved A44 and A59. All 100 passed.
- Confidence s5 initially demoted odo_0415 because a padded crop weakened the polarity signal. Selecting the strongest supported placement for matching tenths restored the reference. All 101 passed. Polarity retry s5b passed 103 and recovered A14. The archived s5b_full trial still accepted the merged A27 reading.
- Grouping same-geometry enhancements with full frames in s6 routed A27 to review. All 104 tests passed, including 93 unchanged tests and 11 additions in tests/test_reliability.py. Run python -m unittest discover -s tests from the application root. Logs and source copies are under the stage directories. The original source is in source_20261215_162229. All 1,439 original analysis files matched saved SHA-256 hashes.

The local FastAPI TestClient also passed /health and [eight multipart requests](http_smoke.csv) through /analyze with real OCR. Response keys, extracted fields, pass choice, candidates, status and redo matched the direct handler. All six named customer examples returned exact values requiring review.

## Release and recovery

[WinSCP files, hashes, AWS checks and rollback](deployment_manifest.txt) covers main.py, parsers/odometer.py and the new analysis/reliability.py. Keep tests and customer artifacts local. No deployment occurred. AWS requires separate approval.
