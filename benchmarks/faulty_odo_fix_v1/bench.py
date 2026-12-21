import csv,json,io,time,sys,hashlib,asyncio,traceback,shutil
from pathlib import Path
import psutil,cv2
D=Path(__file__).resolve().parent
B=D.parent/'faulty_odo_analysis'
stage=sys.argv[1]
root=next(D.glob('source_*')) if stage=='baseline' else D.parents[1]
sys.path.insert(0,str(root))
import main
from starlette.datastructures import UploadFile
proc=psutil.Process()
if stage=='final':
 import analysis.reliability as rel
 import numpy as np
 validate,ocr,rec=rel.validate,main.run_ocr,main.ocr_engine.recognize_txt
 def capture(best,trials):
  validate(best,trials)
  r['passes']=[dict(name=t.name,family=t.family,value=t.value,selected=t is best,
      strength=round(t.strength(),4),evidence=t.evidence,detections=t.detections) for t in trials]
  if best.family=='region':
   selected.append(regions.get((best.pick['raw'],best.pick['confidence'])))
  else:selected.append(frames.get(id(best.detections)))
 def observe(a):
  det=ocr(a)
  frames[id(det)]=a
  return det
 def recognize(images):
  res=rec(images)
  for a,txt,conf in zip(images,res.txts or [],res.scores if res.scores is not None else []):
   regions[(txt.strip(),round(float(conf),3))]=a
  return res
 rel.validate=capture
 main.run_ocr=observe
 main.read_dashboard=lambda img,fn,enhance,lighting,unused,source: rel.read_dashboard(img,fn,enhance,lighting,recognize,source)
a=[Path(x['image']) for x in csv.DictReader(open(B/'ground_truth.csv'))]
sets={'A':a,'B':[Path(x) for x in (D/'validation.txt').read_text().splitlines()],'C':[Path('../Downloads/odo4.png'),Path('dataset/raw_images/odo_0415.jpg')],'dev':[a[i-1] for i in (7,14,15,34,44,52,54,58,59,65,80)]}
for group in sys.argv[2:]:
 dest=D/((dict(A='batch_results',B='regression_results',C='reference_results')[group] if stage=='final' else stage+'_'+group)+'.jsonl')
 done=len(dest.read_text().splitlines()) if dest.exists() else 0
 with dest.open('a') as file:
  for i,path in enumerate(sets[group],1):
   if i<=done:continue
   data=path.read_bytes()
   frames,regions,selected={},{},[]
   r=dict(image=path.name,id=i,sha256=hashlib.sha256(data).hexdigest(),error=None)
   start=time.perf_counter()
   try:
    r['result']=asyncio.run(main.analyze_image(file=UploadFile(file=io.BytesIO(data),filename=path.name),doc_type='odometer',url=None,image_url=None))
   except Exception:r['error']=traceback.format_exc()
   r['elapsed']=round(time.perf_counter()-start,3)
   r['peakMB']=round(proc.memory_info().peak_wset/1048576,1)
   if stage=='final' and selected and selected[0] is not None:
    folder=D/'debug_images'/group
    folder.mkdir(parents=True,exist_ok=True)
    img=selected[0].copy()
    t=next(t for t in r['passes'] if t['selected'])
    for d in t['detections']:
     color=(0,220,0) if d['box']==(t['evidence']['pick'] or {}).get('box') else (0,80,255)
     cv2.polylines(img,[np.int32(d['box'])],True,color,2)
    cv2.imwrite(str(folder/f'{i:03}.jpg'),img)
   file.write(json.dumps(r,default=lambda x:x.item())+'\n');file.flush()
   if group=='dev' or i%20==0:print(group,i,((r.get('result',{}).get('extractedData',{}).get('odometer') or {}).get('value')),r['elapsed'],r['peakMB'],r['error'],flush=True)


