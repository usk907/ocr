"""Align the final image-aware reparse with the winning angle and verify against raw output."""
from pathlib import Path
import sys,json,cv2,numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]))
import main,analog_deskew as ad
def capture(f,event,v):
 if event=='return' and f.f_code==main.parse_odometer.__code__:
  l=f.f_locals
  p.update(parsed=v,candidates=l['numeric_candidates'],pick=l.get('odo_pick'))
for f in sorted(D.glob('debug_images/*/trace.json')):
 r=json.loads(f.read_text())
 ps=r['passes']
 if r.get('aligned'):continue
 def frame(p):
  return cv2.imread(str(f.parent/(p['frame']+'.jpg')))
 if len(ps)>4:
  last=ps[-1]
  final={k:last[k] for k in ('parsed','candidates','pick')}
  for p in ps[4:]:
   sys.setprofile(capture)
   main.parse_odometer(p['detections'])
   sys.setprofile(None)
   o=p['parsed'].get('odometer') or {}
   p['angleRank']=[int(bool(o)),ad._upright_dial_anchor_score(p['detections'],frame(p).shape[0]),o.get('confidence',0)]
   p['angleParse']=p['parsed']
  best=max(ps[4:],key=lambda p:p['angleRank'])
  if best['detections']:
   best.update(final)
   if 'wheel' in last:best['wheel']=last.pop('wheel')
  best['angleWinner']=True
 for p in ps:
  if p.get('angle') is None or p.get('angleWinner'):
   if p['selected'] and r['result']['redoRequired']:
    for q in r['result']['candidateParameters']:p['parsed'][q['field']]={k:v for k,v in q.items() if k!='field'}
    p['parsed']['_clipped']=bool((p['pick'] or {}).get('suspected_clipped'))
   p['rank']=main._pass_rank(p['detections'],p['parsed'])
  if p['selected']:
   c=next((v for v in r['result']['candidateParameters'] if v['field']=='odometer'),{})
   assert (p['pick'] or {}).get('value')==c.get('value'),r['id']
  b=frame(p)
  for d in p['detections']:
   color=(0,200,0) if d['box']==(p.get('pick') or {}).get('box') else (0,80,255) if any(q['box']==d['box'] for q in p['candidates']) else (255,180,0)
   cv2.polylines(b,[np.int32(d['box'])],True,color,2)
  cv2.imwrite(str(f.parent/(p['frame']+'_boxes.jpg')),b)
 if not max((p for p in ps if 'rank' in p),key=lambda p:p['rank'])['selected']:
  print(r['id'],[(p['frame'],p.get('rank'),p['selected']) for p in ps if 'rank' in p]);continue
 if len(ps)<=4:
  a=frame(ps[max(range(min(3,len(ps))),key=lambda j:ps[j]['rank'])])
  h,w=a.shape[:2]
  a=a[int(h*.15):int(h*.85),int(w*.15):int(w*.85)]
  angle=ad.estimate_drum_tilt_angle(a) or 0
  cv2.imwrite(str(f.parent/'diagnostic_only_deskew.jpg'),ad.rotate_bound(a,angle))
 r['aligned']=True
 f.write_text(json.dumps(r,indent=1))
print(len(list(D.glob('debug_images/*/trace.json'))))


