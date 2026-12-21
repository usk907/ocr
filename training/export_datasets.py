"""Export only human approved labels. Standard library plus Pillow required for crops."""
import json,shutil,csv,random
from pathlib import Path
ROOT=Path(__file__).resolve().parent; items=json.loads((ROOT/'annotations/annotations.json').read_text())['items']; imgs=ROOT/'original_images'
# Assign each exact duplicate hash to same provisional split. Correlated groups can be supplied via split_group.
groups={}
for x in items: groups.setdefault(x.get('split_group') or x['sha256'],[]).append(x)
keys=sorted(groups); random.Random(104729).shuffle(keys); n=len(keys); splits={k:('train' if i<int(n*.70) else 'val' if i<int(n*.85) else 'test') for i,k in enumerate(keys)}
for x in items:x['split']=splits[x.get('split_group') or x['sha256']]
(ROOT/'manifests/split_manifest.json').write_text(json.dumps([{'file':x['file'],'group':x.get('split_group'),'split':x['split']} for x in items],indent=2))
try: from PIL import Image
except ImportError: Image=None
for typ,folder in [('mechanical','mechanical_recognition'),('digital','digital_recognition')]:
 dest=ROOT/folder; (dest/'images').mkdir(exist_ok=True); labels=[]
 for x in items:
  if not(x.get('approved') and x.get('readability')=='readable' and x.get('display_type')==typ and x.get('reading','') and x.get('bbox_xyxy')): continue
  if Image is None: continue
  im=Image.open(imgs/x['file']).convert('RGB'); box=x['bbox_xyxy']; crop=im.crop(tuple(map(int,box))); name=f"{x['image_id']}_{x['split']}.jpg";crop.save(dest/'images'/name,quality=95); labels.append(f"images/{name}\t{x['reading']}")
 (dest/'label.txt').write_text('\n'.join(labels)+('\n' if labels else ''),encoding='utf-8')
# YOLO detector exports only approved boxes, grouped split. Single class: odometer.
for split in ('train','val','test'):
 for sub in ('images','labels'):(ROOT/'detector_dataset'/sub/split).mkdir(parents=True,exist_ok=True)
 for p in (ROOT/'detector_dataset/images'/split).iterdir():p.unlink()
 for p in (ROOT/'detector_dataset/labels'/split).iterdir():p.unlink()
for x in items:
 b=x.get('bbox_xyxy');
 if not(x.get('approved') and b and x.get('readability')!='unreadable'):continue
 try: from PIL import Image
 except ImportError: continue
 im=Image.open(imgs/x['file']); w,h=im.size; x1,y1,x2,y2=map(float,b); s=x['split']; shutil.copy2(imgs/x['file'],ROOT/'detector_dataset/images'/s/x['file']); (ROOT/'detector_dataset/labels'/s/(Path(x['file']).stem+'.txt')).write_text(f"0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n")
(ROOT/'detector_dataset/data.yaml').write_text('path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: odometer\n')
