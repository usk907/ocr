import csv,json,hashlib,statistics,collections
from pathlib import Path
D=Path(__file__).resolve().parent
groups={}
for line in """scale|Merged speed markings|parsers/odometer.py 83-93 _is_merged_speedo_ticks and 349-366 parse_odometer|The four-digit adjacent-tick test misses longer or skipped ticks. Check radial position and neighboring scale labels before ranking.|Real totals resembling tick sequences
mark|Printed identifiers|parsers/odometer.py 349-366 parse_odometer|Fallback accepts printed part numbers. Exclude peripheral captions using dial geometry and text context.|Edge-mounted displays
clock|Clock or trip interference|parsers/odometer.py 298-308 and 349-366 parse_odometer|Nearest-label and digit-length rules admit time fragments. Associate TOTAL and ODO by row, retain separators and distinguish trip-only screens.|Short valid totals and stacked labels
merge|Scale attached to drums|parsers/odometer.py 96-108 _strip_leading_speedo_tick|Prefix cleanup misses single scale digits. Re-read the rectangular drum window separately.|Loss of genuine leading digits
rank|Pass selection|main.py 143-166 _pass_rank and run_best_pass 182-262|Orientation and confidence can outweigh repeated full readings. Compare same-region coverage and agreement before accepting a shorter or conflicting string.|Correlated wrong votes and added inference time
angle|Deskew angle selection|analog_deskew.py 128-150 deskew_and_read_analog|Angle comparison uses image-free parsing and anchors. Re-evaluate competing angles with raw crops before discarding them.|Latency and spurious angled readings
digital|LCD routed to wheel check|parsers/odometer.py 258-280 parse_odometer and main.py 341-348 _build_extraction_status|Six-digit eligibility includes digital displays. Gate wheel checks on actual drum boundaries and retain review on conflicting evidence.|Mechanical displays with weak borders
wheel|Ambiguous mechanical crop|analysis/decimal_wheel.py 338-366 analyze_decimal_wheel|Weak end-cell evidence leaves the integer unresolved. Rectify and compare the full last cell across independent crops.|Glare mimicking a bright drum
whole|Tenths classified whole|analysis/decimal_wheel.py 352-360 analyze_decimal_wheel|Uniform core statistics can miss a contrasting end wheel. Compare expanded cell boundaries and polarity before whole acceptance.|Factor-of-ten errors on integer dials
mixed|Wheel digit and placement|main.py 111-124 run_ocr and analysis/decimal_wheel.py 352-360 analyze_decimal_wheel|The small end digit changed across views. Re-read the last cell at original resolution before testing polarity.|Unstable rolling wheels
short|Incomplete OCR|main.py 111-124 run_ocr and 158-166 _is_confident_match|A partial string can score highly. Check both display edges and retry a padded native-resolution crop before early exit.|Extra ticks included in crop
digit|Digit recognition|main.py 111-124 run_ocr|Character substitutions persist despite token confidence. Compare aligned glyphs across local contrast variants and review disagreements.|More review for worn displays
orientation|Orientation and recognition|main.py 182-235 run_best_pass|Only original and quarter turns are directly tested. Try 180 degrees and local row rectification when anchors disagree.|Latency and reversed digit confusion
punct|Fragmented numeric token|parsers/odometer.py 180-199 parse_odometer and main.py 286-322 _build_extraction_status|Repeated punctuation splits the distance and a trip can satisfy success. Re-read the same row and require an odometer for odometer acceptance.|True trip decimals and compatibility
faint|Insufficient distance evidence|main.py 59-76 decode_and_resize and 92-99 enhance_adaptive|No reliable full distance survives. Try a native-resolution LCD crop with local contrast before requesting recapture.|Noise amplification
verify|Unresolved visual reference|main.py 111-124 run_ocr|Obtain a second visual label or recapture before scoring.|Incorrect labels
redo|Insufficient source detail|main.py 286-356 _build_extraction_status|Retain redo and request a closer focused photo showing total mileage.|Additional capture effort
ok|Exact value|main.py 286-365 _build_extraction_status|Retain review flags and regression-test these examples.|Loss of valid results""".splitlines():
 k,*fields=line.split('|');groups[k]=fields
rows=[]
truth=list(csv.DictReader(open(D/'ground_truth.csv')))
notes=(D/'review.txt').read_text(encoding='utf-8-sig').splitlines()
assert len(truth)==len(notes)
with open(D/'batch_results.jsonl','w',encoding='utf8') as out:
 for g,line in zip(truth,notes):
  i=int(g['id'])
  folder=D/f'debug_images/{i:02}'
  r=json.loads((folder/'trace.json').read_text())
  assert r['aligned'] and r['sha256']==g['sha256']==hashlib.sha256((folder/'original.jpg').read_bytes()).hexdigest()
  a=r['result']
  p,=[x for x in r['passes'] if x['selected']]
  assert [x['text'] for x in p['detections']]==[x['text'] for x in a['allDetectedData']]
  c=next((v for v in a['candidateParameters'] if v['field']=='odometer'),{})
  actual=(a['extractedData'].get('odometer') or {}).get('value')
  target=float(g['expected']) if g['expected'] else None
  sat=actual is not None and a['status']=='success' and not a['redoRequired'] and c['level']=='high' and not c.get('requiresReview')
  k,n=line.split(' ',1)
  contradiction=k.startswith('!')
  k=k.lstrip('!')
  group,source,fix,risk=groups[k]
  result='blank' if actual is None else 'unverified' if target is None else 'correct' if target==actual else 'incorrect'
  rejected=target is not None and actual is None and c.get('value')==target
  priority=('Expected rejection' if g['readability']=='Unreadable' and a['redoRequired'] else 'P0' if sat and (result=='incorrect' or contradiction) else 'P3' if target is None else 'P2' if rejected else 'OK' if result=='correct' else 'P1')
  fields={key:c.get(key) for key in ['confidence','ocrConfidence','decimalPlacementConfidence','decimalStatus','level','requiresReview']}
  fields.update({key:a[key] for key in ['status','redoRequired','passUsed','lighting','processingTimeSec']})
  row=dict(**g,filename=Path(g['image']).name,actual=actual,candidate=c.get('value'),**fields,expectedJavaSatisfied=sat,visual_conflict_without_exact_total=contradiction,classification=result,priority=priority,group=group,root_cause=n,source=source,recommended_fix=fix,risk=risk,reason=(p['pick'] or {}).get('decimal_reason'),message=a['message'],overlay=f"debug_images/{i:02}/{p['frame']}_boxes.jpg",error=r['error'])
  rows.append(row)
  out.write(json.dumps(dict(r,**row))+'\n')
  (folder/'finding.txt').write_text(f"{row['filename']}  {priority}  {group}\n{n}\nSelected {p['frame']}   Candidate {c.get('value')}   Returned {actual}\n{a['message']}\n{source}\n{fix}\n")
with open(D/'failure_analysis.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for key in ['priority','classification','readability']:print(collections.Counter(x[key] for x in rows))
for x in rows:
 if x['expected']:print(x['id'],x['filename'],x['expected'],x['actual'],x['priority'],x['group'])

