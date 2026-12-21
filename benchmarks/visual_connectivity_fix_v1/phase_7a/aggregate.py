import json,csv,pathlib,re,statistics
p=pathlib.Path('benchmarks/visual_connectivity_fix_v1/phase_7a'); b=[json.loads(x) for x in (p/'baseline_results.jsonl').open()]; s=[json.loads(x) for x in (p/'shadow_results.jsonl').open()]; labels={}
for fn,src in [('benchmarks/faulty_odo_analysis/ground_truth.csv','faulty_customer'),('benchmarks/faulty_odo_fix_v1/validation_labels.csv','validation128')]:
 for x in csv.DictReader(open(fn,encoding='utf-8-sig')):
  if x.get('expected','').strip():labels[pathlib.Path(x['image']).name]=(x['expected'],src)
def ds(v):return re.sub(r'\D','',str(v or ''))
def num(v):
 try:return float(str(v).replace(',','')) if v is not None else None
 except:return None
def lev(a,b):
 a,b=ds(a),ds(b);d=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  q=[i]
  for j,y in enumerate(b,1):q.append(min(q[-1]+1,d[j]+1,d[j-1]+(x!=y)))
  d=q
 return d[-1]
def accept(x):
 o=(x.get('semantic_response',{}).get('extractedData')or{}).get('odometer')or{}
 return not x.get('redo') and o.get('value') is not None and not o.get('requiresReview',True)
rows=[]; cand=[]; mismatch=[]
for x,y in zip(b,s):
 name=pathlib.Path(x['path']).name
 if (x.get('semantic_response')or{}).copy() != (y.get('semantic_response')or{}).copy():
  j1=x.get('semantic_response')or{};j2=y.get('semantic_response')or{};j1.pop('processingTimeSec',None);j2.pop('processingTimeSec',None)
  if j1!=j2:mismatch.append(name)
 lab=labels.get(name)
 if not lab:continue
 exp,src=lab; pred=x.get('reading'); o=(x.get('semantic_response',{}).get('extractedData')or{}).get('odometer')or{};v1=num(exp);v2=num(pred);exact=v1 is not None and v2 is not None and v1==v2;logs=y.get('visual_log')or'';vals=re.findall(r'\[OCR-RANK\].*?value=([^ ]+)',logs);available=any(ds(v)==ds(exp) for v in vals)
 rows.append({'image':name,'source':src,'expected':exp,'prediction':pred,'exact':exact,'raw_digit_exact':ds(exp)==ds(pred),'digit_count_exact':len(ds(exp))==len(ds(pred)),'decimal_exact':('.' in exp)==('.' in str(pred)) and ('.' not in exp or str(pred).find('.')==exp.find('.')),'cer':lev(pred,exp)/max(1,len(ds(exp))),'blank':pred is None,'redo':x.get('redo'),'review':o.get('requiresReview'),'confidence':o.get('confidence'),'level':o.get('level'),'accepted':accept(x),'candidate_available_rank_log':available})
 cand.append({'image':name,'expected':exp,'winner':pred,'candidate_values':'|'.join(vals),'candidate_available':available,'oracle_upper_bound':bool(exact or available)})
for fn,rs in [('accuracy_comparison.csv',rows),('candidate_availability.csv',cand)]:
 with (p/fn).open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def met(rs):
 n=len(rs);acc=[x for x in rs if x['accepted']];correct=sum(x['exact'] for x in acc)
 return {'n':n,'exact':sum(x['exact'] for x in rs),'accuracy':sum(x['exact'] for x in rs)/n if n else 0,'raw_digit_exact':sum(x['raw_digit_exact'] for x in rs),'digit_count_exact':sum(x['digit_count_exact'] for x in rs),'decimal_exact':sum(x['decimal_exact'] for x in rs),'mean_CER':statistics.mean(x['cer'] for x in rs) if n else 0,'blank':sum(x['blank'] for x in rs),'redo':sum(x['redo'] for x in rs),'review':sum(bool(x['review']) for x in rs),'accepted':len(acc),'accept_coverage':len(acc)/n if n else 0,'accept_precision':correct/len(acc) if acc else None,'wrong_high_conf':sum(x['level']=='high' and not x['exact'] for x in rs),'candidate_available':sum(x['candidate_available_rank_log'] for x in rs),'oracle_upper_bound':sum(x['oracle_upper_bound'] for x in cand)}
groups={k:met([x for x in rows if x['source']==k]) for k in set(x['source'] for x in rows)};summary={'groups':groups,'combined':met(rows),'semantic_mismatches':mismatch};(p/'aggregate_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary))
