from report_fix import *
def table(cols,items):
 keys=cols.split()
 def line(values):
  return '| '+' | '.join(str(v) if v is not None else '—' for v in values)+' |'
 return '\n'.join([line(keys),line(['---']*len(keys))]+[line(r[k] for k in keys) for r in items])
def names(ds,key):
 return ', '.join(r['image'] for r in comparison if r['dataset']==ds and r[key]) or 'none'
def group(ds):
 return [r for r in comparison if r['dataset']==ds]
def fmt(v):
 return 'blank' if v is None else str(v)
def detail(r):
 return dict(ID=r['id'],file=r['image'],expected=r['expected'],before=fmt(r['before_value']),after=fmt(r['after_value']),
             outcome=r['after_outcome'],action='redo' if r['after_redo'] else 'satisfied' if r['after_satisfied'] else 'review' if r['after_review'] else 'no total')
main=[z for z in results[:9] if z['stage']!='s5b_full']
a,b,c=main[1::2]
assert all(z['exceptions']==0 for z in main)
assert len(comparison)==212 and len(byhash)==211
assert all(r['debug'] for r in comparison)
def listids(ds,condition):
 return ', '.join(str(r['id']) for r in group(ds) if condition(r)) or 'none'
def risk(ds):
 return listids(ds,lambda r:r['after_satisfied'] and not r['expected'])
def allrate(z):
 return f"{z['exact']}/{z['n']} ({100*z['exact']/z['n']:.1f}%)"
report=f"""# Legacy odometer OCR reliability review

**Hold deployment.** Customer exact extraction reached {a['exact']}/43 ({a['accuracy_pct']}%), below the 95% target. Verified incorrect high-confidence returns fell from 23 to {a['false_high']}. Only {a['exact_satisfied']} correct customer totals would pass TrackerPal without review. On the separate validation split, correct automatic results changed from 27 to {b['exact_satisfied']}. That loss of automation is a material regression.

## Results by dataset

A contains the customer failures. B is the approved 128-image substitute. C contains the two available photo references.

{table('dataset stage n verified exact accuracy_pct wrong verified_blank blank false_high rejected decimal_error missing_tenths regressed',main)}

{table('dataset stage review review_pct redo redo_pct satisfied exact_satisfied false_satisfied unreadable unreadable_redo unreadable_satisfied exceptions',main)}

- Exact compares the extracted odometer numerically, ignoring leading zeros and requiring tenths. All labeled rows are clearly readable. Accuracy includes blanks in that denominator. Verified exact returns across all requests changed from {allrate(main[0])} to {allrate(a)} on A, {allrate(main[2])} to {allrate(b)} on B and {allrate(main[4])} to {allrate(c)} on C. These are minimum known yields. Unlabeled returns have unknown correctness.
- Wrong and false high require a reference. False high uses the returned odometer level. Blank counts every missing total, including trip-only responses. Redo and review percentages use all requests. Review counts only returned odometers carrying requiresReview. Rejected counts a correct odometer in candidateParameters withheld by redo. Decimal error counts an exact factor-of-ten shift. Missing tenths separately counts a returned integer equal to the whole part of a fractional reference. Combined digit errors can evade both measures.
- TrackerPal OdometerOcrService.java, lines 138–190 in trackerpal/src/main/java/com/newtel/abt/service, checks redo false, an available odometer and review false. Satisfaction is modeled from the Python response. Java was inspected and left unchanged. No live integration run occurred. A reviewed exact value counts for extraction but does not satisfy this check.
- A includes 43 clear, 34 partial and five unreadable or missing totals. A3 and A4 share bytes and have no reference. Both requests count for load and status, neither for accuracy. B has 64 clear, 46 unverified and 18 unreadable. Across 212 requests there are 211 SHA-256 hashes with no cross-set byte matches. Similar shots of the same dashboard remain correlated, including B54 and B117. No pooled accuracy is claimed. A rotation-aware 63-bit perceptual hash screen flagged A3/A4, B54/B117 and B56/B119 within eight bits, with no cross-set flags. This heuristic can miss related photos. Removing the second image in each flagged pair leaves A accuracy unchanged. B then changes from {results[-2]["exact"]}/{results[-2]["verified"]} to {results[-1]["exact"]}/{results[-1]["verified"]}, with {results[-1]["false_high"]} final false highs. See [similarity flags](similarity_flags.csv).
- A uses the existing visual labels. Eleven development cases and subsequent full A inspection informed changes. Among the other 32 clear cases, {sum(r['after_outcome']=='exact' and r['sha256'] not in dev for r in group('A'))} were exact. A is a selected diagnostic sample. B uses the archived annotation manifest validation split from the 796 raw images. The 121-image list could not be recovered, so performance on that specific set remains unknown. The validation labels were read visually from images and enlarged regions separately from scoring. B outcomes were examined after the final code freeze. No second human adjudication or vehicle records were available. Treat the visual references as provisional.
- The two C files, odo4.png and odo_0415.jpg, were visually checked at 8429.5 and 27722.4. Both remain high confidence. The unavailable odo1.jfif has synthetic 144969 wheel coverage only.

## Errors and operational risk

Previously exact extractions lost on A — {names('A','regressed')}. On B — {names('B','regressed')}. On C — {names('C','regressed')}.

B files losing a previously correct automatic acceptance, including newly reviewed exact returns — {names('B','lost_correct_satisfaction')}.

Wrong high-confidence files on A — {names('A','after_false_high')}. On B — {names('B','after_false_high')}. Unverified automatic acceptances by ID on A — {risk('A')}. On B — {risk('B')}.

A wrong IDs — {listids('A',lambda r:r['after_outcome']=='wrong')}. Clear blanks — {listids('A',lambda r:r['expected'] and r['after_outcome']=='blank')}. Unreadable cases without redo — {listids('A',lambda r:r['readability']=='Unreadable' and not r['after_redo'])}.

Incomplete boxes can omit a leading digit (A5). A12 favors a short secondary row. A27 merges a dial mark and misses the contrasting wheel. A misplaced scale digit can survive even with strong recognizer agreement. On B, narrow dark tenths on a light cell can disappear from otherwise legible totals. A unit or dial context still cannot guarantee completeness. Priority follow-up is to localize both ends of the display, separate total and trip rows and validate the rightmost cell independently. Recheck on new vehicle-disjoint labels before relaxing review or releasing.

[All comparisons](before_after_comparison.csv) includes hashes, per-request status, candidate values, alternative readings and debug paths. [Review queue](remaining_failures.csv) lists all cases except verified exact automatic successes, including correct reviewed totals and unknowns. The weakest dimension is a diagnostic indicator. Selected-pass debug images use green for a selected box and orange for other detections. Crop coordinates are local. Raw detections and evidence are in batch_results.jsonl, regression_results.jsonl and reference_results.jsonl.

Both remaining B false highs have a correctly located decimal wheel but a wrong final digit. The selected passes read 604520 and 445210, yielding 60452.0 and 44521.0 where the photos show 60452.1 and 44521.1. The missing_tenths measure captures this numerical loss even when OCR substituted zero. Six B regressions include four wrong reviewed totals and two blanks.

{table('ID file expected before after outcome action',[detail(r) for r in group('B') if r['regressed'] or r['after_false_high']])}

## Every clear customer case

{table('ID file expected before after outcome action',[detail(r) for r in group('A') if r['expected']])}

## Runtime and memory

{table('dataset stage mean median p95 maximum peak_MiB',main)}

Times are handler seconds with nearest-rank P95. bench.py invokes the async legacy handler with uploads in a single Windows Python 3.14 process. No network, transport authentication or cold model startup is included. A baseline comes from the instrumented investigation. B and C baseline use the source snapshot. Profiling, competing local jobs and retained debug buffers affect comparison. Peak is the cumulative Windows process working-set high-water mark through each group, measured with benchmark-only psutil. The final order was C, A, B. A baseline peak was unavailable. These figures cannot establish headroom under concurrent load on the 1 GB, 2 vCPU Python 3.11 AWS host.

## Root causes and changes

1. The original selector could favor clocks, merged ticks, printed codes or a trip. parsers/odometer.py now filters candidates before ranking, reusing dashboard geometry and reading parsing. Label alignment, row location, scale sequences, unit context and box quality influence selection. Bare decimals remain conservative because trips also use decimals.
2. main.py routes legacy odometer calls through analysis/reliability.py. The original score could reward a confident fragment over a complete read. The new selector weighs confidence, box shape, digit count, label context, clipping, wheel evidence and repeated readings. It tests quarter turns and upside-down orientation with early exits, conditional lighting enhancement and one estimated central deskew. Full-frame enhancements count with the original for support. Orientations give a small ranking hint. Crop variants share one vote. All passes still share an OCR model.
3. A missed or truncated line can survive full-frame detection. Up to three line or km-anchored windows use original pixels when retained up to four megapixels, otherwise resized input. Enlarged color, grayscale CLAHE and low-contrast Otsu variants go directly to the existing recognizer. A conditional polarity retry requires matching six-digit reads, prefix support and wheel evidence. No invented digit padding.
4. The prior mechanical test could reject integer LCDs and miss off-center tenths. Image polarity, labels and dial context now gate the existing wheel logic. A contrasting end cell inside a marker window can provisionally resolve an ambiguous wheel under review. There is no blanket decimal shift.
5. Digit recognition, display, selection, completeness, placement and agreement constrain confidence independently. Competing readings and uncertain ends trigger review. The existing response builder retains redo and candidate handling. These are heuristic scores without probability calibration. The API schema, V2 route, Java, infrastructure and runtime dependencies remain unchanged.

## Incremental checks

{table('stage exact wrong blank false_high regressed mean median p95 maximum peak_MiB',results[9:17])}

Development IDs were 7, 14, 15, 34, 44, 52, 54, 58, 59, 65 and 80. Stage regressions compare with the prior stage. Main regressions compare with baseline. [Performance CSV](performance_comparison.csv) also retains C stage results and the first full trial.

- Original 93 tests passed. Eligibility s1 passed 96. Removing magnitude preference lost A58 to a shorter competing number. Cross-pass comparison s2 restored it and passed 97. On A34, dial scoring favored an incorrect tenths variant.
- Crop recognition s3 passed 98. Ambiguous placement withheld some complete strings. Wheel gating and scoring s4 restored A34 and resolved A44 and A59. All 100 passed.
- Confidence s5 initially demoted odo_0415 because a padded crop weakened the polarity signal. Selecting the strongest supported placement for matching tenths restored the reference. All 101 passed. Polarity retry s5b passed 103 and recovered A14. The archived s5b_full trial still accepted the merged A27 reading.
- Grouping same-geometry enhancements with full frames in s6 routed A27 to review. All 104 tests passed, including 93 unchanged tests and 11 additions in tests/test_reliability.py. Run python -m unittest discover -s tests from the application root. Logs and source copies are under the stage directories. The original source is in source_20261215_162229. All 1,439 original analysis files matched saved SHA-256 hashes.

The local FastAPI TestClient also passed /health and [eight multipart requests](http_smoke.csv) through /analyze with real OCR. Response keys, extracted fields, pass choice, candidates, status and redo matched the direct handler. All six named customer examples returned exact values requiring review.

## Release and recovery

[WinSCP files, hashes, AWS checks and rollback](deployment_manifest.txt) covers main.py, parsers/odometer.py and the new analysis/reliability.py. Keep tests and customer artifacts local. No deployment occurred. AWS requires separate approval.
"""
(D/'summary.md').write_text(report,encoding='utf8')


