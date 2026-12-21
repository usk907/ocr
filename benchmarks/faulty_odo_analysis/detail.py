from pathlib import Path
import json,sys
for i in map(int,sys.argv[1:]):
 r=json.loads((Path(__file__).parent/f'debug_images/{i:02}/trace.json').read_text())
 for p in r['passes']:
  if p['selected'] or any(c['value']>=1000 for c in p['candidates']):
   print(i,p['frame'],'*' if p['selected'] else '',[(v['text'],round(min(x for x,y in v['box'])),round(min(y for x,y in v['box']))) for v in p['detections'] if len(v['text'])>2],[(c['raw'],c['value'],c['decimal_reason'],c==p['pick']) for c in p['candidates']])
