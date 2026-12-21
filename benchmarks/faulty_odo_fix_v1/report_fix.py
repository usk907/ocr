from metrics import *
from collections import defaultdict
stages=['s1','s2','s3','s4','s5','s5b','s6']
results=[]
comparison=[]
byhash=defaultdict(list)
for ds,labels in truth.items():
 for i,l in enumerate(labels,1):
  byhash[l['sha256']].append(ds+str(i))
def add(ds,stage,raw,labels,prev=None):
 rows=measured(raw,labels)
 z=summary(ds,stage,rows)
 z.update(verified_blank=sum(r['verified'] and r['outcome']=='blank' for r in rows),
          regressed=sum(p['outcome']=='exact' and r['outcome']!='exact' for p,r in zip(prev or [],rows)),
          unreadable=sum(l['readability'].lower()=='unreadable' for l in labels),
          unreadable_redo=sum(l['readability'].lower()=='unreadable' and r['redo'] for l,r in zip(labels,rows)),
          unreadable_satisfied=sum(l['readability'].lower()=='unreadable' and r['satisfied'] for l,r in zip(labels,rows)),
          missing_tenths=sum(bool(l['expected']) and not float(l['expected']).is_integer() and r['value']==int(float(l['expected'])) for r,l in zip(rows,labels)),
          unique=len({l['sha256'] for l in labels}))
 results.append(z)
 return rows
for ds,filename in zip('ABC',['batch','regression','reference']):
 labels=truth[ds]
 name=filename+'_results.jsonl'
 old=add(ds,'baseline',before[ds],labels)
 add(ds,'s5b_full',records(D/'s5b_full'/name),labels,old)
 raw=records(D/name)
 new=add(ds,'final',raw,labels,old)
 for i,(r,l,p,q) in enumerate(zip(raw,labels,old,new),1):
  peers=byhash[l['sha256']]
  trial=next((t for t in r.get('passes',[]) if t['selected']),{})
  dims=trial.get('evidence',{}).get('dimensions',{})
  link=f'debug_images/{ds}/{i:03}.jpg'
  row=dict(dataset=ds,id=i,image=r['image'],sha256=l['sha256'],overlap=' '.join(peers) if len(peers)>1 else '',
           readability=l['readability'],expected=l['expected'],type=l.get('type',''),notes=l.get('notes',''),
           regressed=p['outcome']=='exact' and q['outcome']!='exact',
           lost_correct_satisfaction=p['satisfied'] and p['outcome']=='exact' and not(q['satisfied'] and q['outcome']=='exact'),
           weakest=min(dims,key=dims.get) if dims else '',debug=link if (D/link).exists() else '',
           alternatives=' '.join(sorted({str(t['value']) for t in r.get('passes',[]) if t['value'] is not None})))
  for k,z in [('before',p),('after',q)]:
   row.update({k+'_'+key:v for key,v in z.items()})
  comparison.append(row)
for ds,subset in [('A','dev'),('C','C')]:
 labels=[l for l in truth[ds] if ds=='C' or l['sha256'] in dev]
 prev=add(subset+' stages','baseline',[r for r in before[ds] if ds=='C' or r['sha256'] in dev],labels)
 for s in stages:
  prev=add(subset+' stages',s,records(D/(s+'_'+subset+'.jsonl')),labels,prev)
exclude={r['second'] for r in load(D/'similarity_flags.csv')}
for ds,filename in zip('AB',['batch','regression']):
 labels=truth[ds]
 def keep(seq):
  return [r for i,r in enumerate(seq,1) if ds+str(i) not in exclude]
 old=add(ds+' sensitivity','baseline',keep(before[ds]),keep(labels))
 add(ds+' sensitivity','final',keep(records(D/(filename+'_results.jsonl'))),keep(labels),old)
save('before_after_comparison.csv',comparison)
save('remaining_failures.csv',[r for r in comparison if not (r['after_satisfied'] and r['after_outcome']=='exact')])
save('performance_comparison.csv',results)
for z in results[:9]:print(z)
print('overlap',[p for p in byhash.values() if len(p)>1])
print('missing debug',[r['image'] for r in comparison if not r['debug']])
print('lost',[r['image'] for r in comparison if r['regressed']])
print('wrong high',[r['image'] for r in comparison if r['after_false_high']])


