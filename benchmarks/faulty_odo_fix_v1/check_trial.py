from metrics import *
for ds,f in zip('ABC',['batch','regression','reference']):
 raw=records(D/'s5b_full'/(f+'_results.jsonl'))
 rr=measured(raw,truth[ds])
 print(summary(ds,'trial',rr))
 print('wrong high',[(r['image'],q['value'],l['expected']) for r,q,l in zip(raw,rr,truth[ds]) if q['false_high']])
 print('overlap',[(i+1,j+1,d) for i,r in enumerate(raw) for d in truth if d>=ds for j,l in enumerate(truth[d]) if l['sha256']==r['sha256'] and (d!=ds or i<j)])
for s in ['s1','s2','s3','s4','s5','s5b','s6']:
 rr=records(D/(s+'_dev.jsonl'))
 print(s,[r['value'] for r in measured(rr,[l for l in truth['A'] if l['sha256'] in dev])])
print('C',measured(records(D/'reference_results.jsonl'),truth['C']))
