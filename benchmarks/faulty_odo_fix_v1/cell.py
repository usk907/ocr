import cv2,numpy as np
from rapidocr import RapidOCR
a=cv2.rotate(cv2.imread("benchmarks/faulty_odo_analysis/debug_images/14/original.jpg"),0)
v=[]
for x in [520,522,524]:
 for y in [274,277,280]:
  for w in [16,20]:
   b=cv2.resize(a[y:y+24,x:x+w],(48,64),interpolation=2)
   v.extend([b,cv2.cvtColor(cv2.equalizeHist(cv2.cvtColor(b,6)),8)])
res=RapidOCR().recognize_txt(v)
print(list(zip(res.txts,res.scores)))
