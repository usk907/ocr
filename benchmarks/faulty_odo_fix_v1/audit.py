from metrics import *
for record,g in zip(records(D/'batch_results.jsonl'),truth['A']):
 a=assess(record,g)
 if a['satisfied'] or (g['expected'] and a['outcome']!='exact'):
  print(g['id'],g['expected'],a['value'],'SAT' if a['satisfied'] else '',a['chosen'],[(t['name'][:3],t['value'],(t['evidence']['pick'] or {}).get('decimal_status')) for t in record.get('passes',[]) if t['value'] is not None][:9])
