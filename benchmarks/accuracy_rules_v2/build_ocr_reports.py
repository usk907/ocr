from pathlib import Path
import json,csv,statistics,hashlib,shutil,zipfile,runpy,sys,math
from decimal import Decimal,InvalidOperation
import cv2,numpy as np
ROOT=Path(r'C:\Users\kusha\ocr');HERE=Path(__file__).parent;DATA=HERE/'ocr_results';OUT=HERE.parent/'outputs/accuracy_rules_v2';OUT.mkdir(exist_ok=True)
def lines(name):return [json.loads(s) for s in (DATA/name).read_text().splitlines()]
before=lines('baseline.jsonl');after=lines('candidate.jsonl');assert len(before)==len(after)==68
def write(name,rows):
 with (OUT/name).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def num(v):
 try:return Decimal(str(v)) if v is not None and str(v) not in ('','None') else None
 except InvalidOperation:return None
gt={r['sha256']:r for r in csv.DictReader((ROOT/'benchmarks/additional_recovery_v1/verified_ground_truth.csv').open())}
def item(r):return r.get('response',{}).get('extractedData',{}).get('odometer') or {}
def stable(r):
 d=json.loads(json.dumps(r.get('response',{})));d.pop('processingTimeSec',None);return d
def edit(a,b):
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  row=[i]
  for j,y in enumerate(b,1):row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
  prev=row
 return prev[-1]
rows=[]
for a,b in zip(before,after):
 assert a['file']==b['file'];t=gt.get(a['sha256'],{});verified=t.get('verified')=='True' and bool(t.get('expected_numeric'));expected=t.get('expected_numeric') if verified else a.get('expected');v=item(b).get('value');av=item(a).get('value');truth_text=t.get('expected_text') if verified else str(expected or '')
 rows.append({'file':a['file'],'sha256':a['sha256'],'cohort':a['group'],'truth_status':'existing_verified_hash_matched' if verified else 'provisional','expected':expected,'before':av,'after':v,'numerically_correct':None if num(expected) is None else num(v)==num(expected),'public_response_unchanged':stable(a)==stable(b),'blank':v is None,'automatic_accepted':v is not None and item(b).get('level')=='high' and not item(b).get('requiresReview',False) and not b['response'].get('redoRequired',False),'review_required':item(b).get('requiresReview',False),'confidence':item(b).get('confidence'),'before_seconds':a['seconds'],'after_seconds':b['seconds'],'cer':None if not verified else edit(''.join(c for c in truth_text if c.isdigit() or c=='.'),str(v or ''))/max(len(truth_text),1),'digit_count_correct':None if not verified or v is None or t.get('leading_zeros')=='True' else sum(c.isdigit() for c in str(v))==int(t['num_digits']),'decimal_correct':None if not verified or v is None else (num(v)%1==num(expected)%1),'leading_zero_evidence':'not preserved by numeric API' if t.get('leading_zeros')=='True' else ''})
write('before_after_comparison.csv',rows);write('regression_results.csv',[r for r in rows if r['cohort']!='failed51']);write('remaining_failures.csv',[r for r in rows if not r['numerically_correct']]);write('confidence_validation.csv',[{k:r[k] for k in ('file','truth_status','numerically_correct','blank','automatic_accepted','review_required','confidence')} for r in rows])
write('candidate_scoring_diagnostics.csv',[{'file':r['file'],'pass':b.get('response',{}).get('passUsed'),'confidence':item(b).get('confidence'),'ocr_confidence':item(b).get('ocrConfidence'),'decimal_confidence':item(b).get('decimalPlacementConfidence'),'requires_review':item(b).get('requiresReview'),'ranking_change':'none; weights not recalibrated without reliable development labels','diagnostic_log':'runtime_candidate.jsonl'} for r,b in zip(rows,after)])
summary={}
for status in ('existing_verified_hash_matched','provisional'):
 subset=[r for r in rows if r['truth_status']==status and num(r['expected']) is not None];n=len(subset)
 summary[status]={'images':n,'correct':sum(r['numerically_correct'] for r in subset),'numerical_accuracy':sum(r['numerically_correct'] for r in subset)/n if n else None,'blank_rate':sum(r['blank'] for r in subset)/n if n else None,'automatic_acceptance_coverage':sum(r['automatic_accepted'] for r in subset)/n if n else None,'false_high_confidence_accepts':sum(r['automatic_accepted'] and not r['numerically_correct'] for r in subset),'incorrect_rejection_rate':None,'cer':statistics.mean(r['cer'] for r in subset if r['cer'] is not None) if any(r['cer'] is not None for r in subset) else None,'digit_count_accuracy':statistics.mean(r['digit_count_correct'] for r in subset if r['digit_count_correct'] is not None) if any(r['digit_count_correct'] is not None for r in subset) else None,'decimal_accuracy':statistics.mean(r['decimal_correct'] for r in subset if r['decimal_correct'] is not None) if any(r['decimal_correct'] is not None for r in subset) else None}
perf=[]
for mode,rs in [('baseline',before),('candidate',after)]:
 times=sorted(r['seconds'] for r in rs);perf.append({'mode':mode,'images':len(rs),'average_seconds':statistics.mean(times),'p95_seconds':times[math.ceil(.95*len(times))-1],'peak_memory_mb':'not sampled in this run','hardware':'local Windows desktop; not a 1GB/2vCPU server simulation','shadow_enabled':False})
write('performance_comparison.csv',perf);(OUT/'metrics.json').write_text(json.dumps(summary,indent=2));shutil.copy2(DATA/'baseline.jsonl',OUT/'runtime_baseline.jsonl');shutil.copy2(DATA/'candidate.jsonl',OUT/'runtime_candidate.jsonl');shutil.copy2(DATA/'selection.json',OUT/'selection.json')
sys.path.insert(0,str(ROOT));old=runpy.run_path(str(ROOT/'benchmarks/accuracy_rules_v2/baseline_source/analysis/digit_count.py'))['estimate_digit_count'];from analysis.digit_count import estimate_digit_count as new
ab=[];debug=OUT/'debug_images';debug.mkdir(exist_ok=True)
for value in (0,127,255):
 im=np.full((80,270),value,np.uint8);a,b=old(im),new(im);ab.append({'rule':'flat_window_requires_unknown_count','case':f'uniform_{value}','before':str(a),'after':str(b),'result':'improved evidence correctness; no OCR correction claim'})
im=np.full((80,270),255,np.uint8);cv2.putText(im,'314159',(-12,62),cv2.FONT_HERSHEY_SIMPLEX,1.6,0,3);cv2.imwrite(str(debug/'synthetic_clipped_display.png'),im)
for name,image in [('clipped',im),('inverted',255-im)]:
 a,b=old(image),new(image);ab.append({'rule':'coverage_unknown_and_polarity_provenance','case':name,'before':str(a),'after':str(b),'result':'corrected diagnostic evidence only'})
write('rule_ablation_results.csv',ab)
(OUT/'existing_rules_audit.md').write_text('''# Existing rules audit
All 15 requested/current modules were read and inventoried before changes; baseline_inventory.json records hashes/functions and baseline_source preserves their content.

main.py owns request parsing, bounded resizing, response policy and RapidOCR. reliability.py already ranks candidates, applies coverage/decimal ceilings and bounded crop retries. dashboard.py and parsers/odometer.py already discriminate ODO/TRIP, clocks, dial ticks, gear, economy and printed context; they retain fixed digit-length and magnitude priors. Global label presence and repeated OCR family support can overstate evidence; changing those weights requires reliable development truth and per-rule ablation, not arbitrary replacement. validation.py already distinguishes conflicts and review decisions. decimal_wheel.py uses physical color/polarity cues; six-digit division must not be generalized. cropped_odometer.py performs bounded window rereads; no extra recovery was introduced. analog_deskew.py and odometer_localization.py already rectify/rotate candidate regions.

digit_segmentation.py and digit_templates.py provide bounded segmentation and synthetic/real glyph banks. display_reconstruction.py, visual_verification.py, visual_pipeline.py and adaptive_reconstruction.py already compare alternative sequences, shifts and shape evidence with candidate/window budgets and request-local caches. These are shadow diagnostics, not independent proof that the OCR hypothesis is true. Seven-segment support must stay gated by observed structure. No model or OCR pass was added.

Confirmed defect: digit_count.py derived completeness from partition boundaries that always start/end at image edges; firstClipped/lastClipped were hardcoded False. It also inferred polarity from foreground occupancy instead of the selected threshold mode and scored uniform windows. The patch fixes only these unsupported diagnostic claims. Physical count remains a heuristic and is never promoted to production acceptance.
''')
(OUT/'implemented_rules.md').write_text('''# Implemented changes
Only analysis/digit_count.py changes at runtime: uniform low-contrast windows return unknown count; coverage and clipping remain unknown rather than unconditionally complete; polarity follows the selected threshold mask. Existing JSON keys remain, with null for unavailable evidence. Visual shadow mode remains off by default; API response fields and candidate selection remain unchanged. No local learning, scoring recalibration, unbounded preprocessing or extra recovery was added.

Three focused regression tests cover flat windows, clipped display evidence and inverted polarity. The existing 172 tests passed before adding these three. Candidate recognition changes and additional caching were considered but not integrated because no measured accuracy benefit was established. Original 51-failure manifest plus requested available cases and ten previously correct examples produced 68 unique runtime cases; no separately defined 57-image manifest was found. The full 878-image corpus was not rerun.
''')
unchanged=sum(r['public_response_unchanged'] for r in rows)
(OUT/'summary.md').write_text(f'''# Local OCR evidence correction
Updated analysis/digit_count.py; backup in baseline_source. {unchanged}/68 API responses match baseline after excluding processingTimeSec. No numerical accuracy improvement is claimed: this patch corrects shadow diagnostic evidence, not OCR selection. Metrics are in metrics.json and CSVs; existing hash-matched verified labels are separated from provisional labels. Coverage is reported alongside correctness. Incorrect rejection rate cannot be established from these incomplete readability labels; leading-zero completeness cannot be established from numeric API values. CER is against numeric output text and must not be interpreted as full physical wheel transcription accuracy. Independent prospective evaluation and 1GB server performance are not established.

Baseline average {perf[0]['average_seconds']:.3f}s / P95 {perf[0]['p95_seconds']:.3f}s; candidate average {perf[1]['average_seconds']:.3f}s / P95 {perf[1]['p95_seconds']:.3f}s. Sequential runs on a Windows desktop include runtime effects; latency differences do not establish a speedup. Peak memory was not collected in those runs. All visual acceptance remains shadow-only. No Java, AWS, server configuration, detector annotations or deployment changed.

Server update ZIP contains only the changed runtime module, its original rollback copy, tests, hashes and instructions. It is a narrow evidence fix, not completion of all proposed accuracy experiments. Do not enable experimental ranking or visual corrections on the basis of this patch.
''')
for name in ('baseline_inventory.json',):shutil.copy2(ROOT/'benchmarks/accuracy_rules_v2'/name,OUT/name)
shutil.copytree(ROOT/'benchmarks/accuracy_rules_v2/baseline_source',OUT/'baseline_source',dirs_exist_ok=True)
print(json.dumps({'responses_unchanged':unchanged,'metrics':summary,'performance':perf},indent=2))
