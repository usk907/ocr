from report import *
from collections import Counter
import platform,importlib.metadata as md
times=[r['processingTimeSec'] for r in rows]
slow=max(rows,key=lambda r:r['processingTimeSec'])
data=[json.loads(l) for l in (D/'batch_results.jsonl').read_text().splitlines()]
assert len(data)==len(truth)==82
for r in data:
 folder=D/f"debug_images/{int(r['id']):02}"
 assert (D/r['overlay']).exists()
 assert all((folder/(p['frame']+'_boxes.jpg')).exists() for p in r['passes'])
 assert any(folder.glob('*deskew*.jpg'))
 assert r['result']==json.loads((folder/'trace.json').read_text())['result']
assert sum(r['priority']=='P0' and bool(r['expected']) for r in rows)==23
assert sum(r['classification']=='blank' and r['redoRequired'] for r in rows)==22
summary=f"""# Legacy odometer investigation

**4 of 43 visually verified totals were returned exactly (9.3%).** Of the 30 wrong totals, 23 were high confidence without review. All four correct returns carried medium confidence. These are selected customer complaints and cannot estimate normal production accuracy.

## Results

| Visual assessment | Files | Exact | Wrong | Blank odometer | Returned without verified total |
|---|---:|---:|---:|---:|---:|
| Clearly readable | 43 | 4 | 30 | 9 | 0 |
| Partially readable | 34 | — | — | 10 | 24 |
| Unreadable or total absent | 5 | — | — | 4 | 1 |
| All | 82 | 4 | 30 | 23 | 25 |

- All files decoded. 81 distinct SHA-256 hashes. IDs 03 and 04 are od12 - Copy.jpg and od12.jpg. Both were processed and excluded from exact scoring.
- Clear and overall verified accuracy both equal 4/43. Exact numeric comparison ignores leading zeroes but requires the tenths digit. There were no verified references outside the clear set. The remaining 39 files require verification or recapture.
- 22 redo responses and one success with a blank odometer (45, trip only). Four genuinely unreadable redos are expected. ID 60 shows TRIP and a clock without a total, yet returned 4222.
- 23 verified false high-confidence returns. Another 11 high-confidence outputs conflict with visible digits or come from a different field despite an unknown exact total. These are separate P0 review cases. Five other high-confidence outputs lack full labels.
- One isolated tenfold decimal error (44), one combined digit and placement error (74), two unresolved mechanical placements cleared on redo (13, 19). Two correct digital candidates rejected by wheel validation (54, 68). Missing end digits are tracked separately from decimal placement.
- Mean {statistics.mean(times):.3f} s, maximum {max(times):.3f} s (ID {slow['id']}, {slow['filename']}). {sum(bool(r['error']) for r in rows)} handler exceptions. All 82 calls completed. HTTP, proxy and Java timeouts were outside this local test.

## Recommended order for approval

1. **P0 — 23 verified errors and 11 additional conflicts.** Test exclusion of scale labels, part codes and clock rows first. Then check for partial strings and conflicting full readings before early exit. [ID 15](debug_images/15/1_cw_boxes.jpg) captured 104648 but selected the nearer clock 806. [ID 59](debug_images/59/2_ccw_boxes.jpg) selected rim code 89238. [ID 44](debug_images/44/wheel0.png) returned 390094 for 39009.4. Its cropped final cell contributed too little contrast to the whole-wheel test (score 0, background jump −12.1).
2. **P1 — 14 clear misses after separating P0 and P2.** Compare aligned display regions across passes. ID 80 read 13140 at three orientations before deskew returned 1340. ID 32 changed 197305 to 187305 after enhancement. Test a 180° fallback on inverted displays and a padded local crop on faint ones.
3. **P2 — 2 correct candidates cleared.** Check for drum structure ahead of wheel scoring. ID 54 read 035916 and ID 68 read 100372. Both hit ambiguous placement. Retain global thresholds.
4. **P3 — 24 unresolved cases.** Collect second labels for ambiguous wheels, missing segments and obscured totals. Keep four expected redos and four exact readings as controls.

Regression checks should include genuine integer drums, six-digit LCDs, short totals, clock and trip-only screens, arbitrary roll angles and true totals resembling scale labels. Evaluate on an independent routine sample before release.

## Failure groups

IDs link to the selected overlay. See [per-image findings](failure_analysis.csv) for evidence and [full traces](batch_results.jsonl) for alternatives.

| Priority counts | Group and cases | Source | Cause and proposed change | Regression risk |
|---|---|---|---|---|
"""
for k,(name,source,fix,risk) in sorted(groups.items(),key=lambda pair:min(('P0','P1','P2','P3','Expected rejection','OK').index(r['priority']) for r in rows if r['group']==pair[1][0])):
 rr=[r for r in rows if r['group']==name]
 ids=' '.join(f"[{int(r['id']):02}]({r['overlay']})" for r in rr)
 counts=', '.join(f'{k} × {v}' for k,v in sorted(Counter(r['priority'] for r in rr).items()))
 summary+=f'| {counts} | {name} · {ids} | {source} | {fix} | {risk} |\n'
summary+="""
## Evidence and limits

Original-resolution inspection preceded comparison with predictions. Visual labels come from one reviewer. Tentative transcriptions, including complete-looking guesses, are never used as expected values. A question mark means unresolved digits. Readability concerns the total, so a clear trip-only screen can be unusable. Mechanical contrasting right drums are interpreted as tenths. No confirmed uniform mechanical integer example was identified.

The runner adapts local_batch_test.py's UploadFile approach to recursive discovery. It calls main.py analyze_image (467–531) in process with the original JPEG bytes, preserving the complete response under result. The timer includes observation overhead and excludes debug writes. No Java implementation or satisfied field was available. **expectedJavaSatisfied is an estimate** requiring success, a returned high-level odometer, no redo and no review. P0 is provisional under this rule. A success-only consumer would also see seven verified medium-confidence wrong totals and a trip-only success.

For each ID, trace.json contains detections in frame pixels, numeric candidates, picks, wheel diagnostics when called and the raw result. Read frames in index order. The first three are resized input and quarter turns. Adaptive uses the highest ranked orientation. Deskew uses the central 70% of that orientation. Pass names can contain the adaptive suffix even though deskew operates on unenhanced input. The rank tuple orders presence, horizontal majority, unclipped status, four or more integer digits, effective confidence and cue count. Analog angles compete first on presence, anchors and confidence. The winning angle alone gets an image-aware reparse when detections exist.

Green marks each frame's odometer pick, orange other numeric candidates and blue remaining OCR boxes. The selected flag identifies the final frame, even on redo. A shared box can contain several tokens. Wheel PNGs are extracted cores in execution order. No wheel image exists when the wheel test never produced a core. Diagnostic-only deskew files illustrate early exits and were never fed to OCR. Originals are byte copies. Other debug JPEGs are visualizations. The per-image reason identifies the observed stage. Lighting, tilt and blur are visual contributors, not experimentally isolated causes.

To reproduce from the project root, copy run.py, align.py, report.py, summary.py, review.txt and ground_truth.csv to a fresh sibling benchmark directory. Run those four Python scripts in that order with the project virtual environment. Keep sorted dataset order unchanged. The alignment step restores pre-redo values from candidateParameters, associates the final reparse with its winning angle and checks selection against the response. Review annotations use CSV order and an initial ! for a visible conflict without exact ground truth. Reassess them for any changed model or dataset. No production changes were made.
"""
(D/'summary.md').write_text(summary,encoding='utf8')
(D/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),versions={m:md.version(m) for m in ['rapidocr','onnxruntime','numpy','fastapi']},sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path('main.py'),Path('analog_deskew.py'),Path('parsers/odometer.py'),Path('analysis/decimal_wheel.py'),*Path('.venv/Lib/site-packages/rapidocr/models').glob('*.onnx')]}),indent=2))
print(summary.split('Mean ')[1][:110])
