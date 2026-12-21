import json,cv2,numpy as np
from pathlib import Path
from rapidocr import RapidOCR
d=Path(__file__).parent
engine=RapidOCR()
for row in (json.loads(l) for l in (d/'batch_results.jsonl').read_text().splitlines()):
 if row['id'] not in (5,55,77):continue
 t=next(t for t in row['passes'] if t['selected'])
 box=np.float32(t['evidence']['pick']['box'])
 print(row['id'],box)
 a=cv2.imread('dataset/faulty_odo/'+row['image'])
 if t['name'].startswith('rotated_90_cw'):a=cv2.rotate(a,0)
 v=[]
 for pad in (.22,.32,.4):
  p=box.copy()
  p[[0,3]]-=pad*(p[[1,2]]-p[[0,3]])
  w,h=288,64
  m=cv2.getPerspectiveTransform(p,np.float32([[0,0],[w,0],[w,h],[0,h]]))
  crop=cv2.warpPerspective(a,m,(w,h))
  g=cv2.cvtColor(crop,6)
  v.extend([crop,cv2.cvtColor(cv2.equalizeHist(g),8),cv2.cvtColor(cv2.createCLAHE(3.,(6,2)).apply(g),8)])
 r=engine.recognize_txt(v)
 print(list(zip(r.txts,r.scores)))

