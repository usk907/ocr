import cv2,numpy as np
from rapidocr import RapidOCR
a=cv2.rotate(cv2.imread("benchmarks/faulty_odo_analysis/debug_images/14/original.jpg"),0)
v=[]
for x in [440,445]:
 for y in [270,274]:
  for w in [100,110]:
   b=cv2.resize(a[y:y+32,x:x+w],(240,72),interpolation=2)
   for edge in [521,523,525]:
    b=cv2.resize(a[y:y+32,x:x+w],(240,72),interpolation=2)
    b[:,int(240*(edge-x)/w):]=255-b[:,int(240*(edge-x)/w):]
    v.extend([b,cv2.cvtColor(cv2.equalizeHist(cv2.cvtColor(b,6)),8)])
res=RapidOCR().recognize_txt(v)
print(list(zip(res.txts,res.scores)))

