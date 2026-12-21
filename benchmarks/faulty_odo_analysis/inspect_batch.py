import csv,json,re
from pathlib import Path
D=Path(__file__).resolve().parent
for g in csv.DictReader(open(D/'ground_truth.csv')):
 i=int(g['id'])
 f=D/f'debug_images/{i:02}/trace.json'
 if not f.exists():break
 r=json.loads(f.read_text())
 a=r['result']
 c=next((v for v in a['candidateParameters'] if v['field']=='odometer'),{})
 p=next(v for v in r['passes'] if v['selected'])
 print(i,g['expected'] or '-',c.get('value','-'),c.get('level','-'),c.get('decimalStatus','-'),a['status'],p['frame'], ' '.join(d['text'] for d in p['detections'] if re.search(r'\d.*\d.*\d',d['text'])), '|',','.join(dict.fromkeys(str(q['value']) for v in r['passes'] for q in v['candidates'] if q['value']>=100)))
