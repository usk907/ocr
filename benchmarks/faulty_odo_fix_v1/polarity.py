import cv2,numpy as np
from rapidocr import RapidOCR
a=cv2.rotate(cv2.imread("benchmarks/faulty_odo_analysis/debug_images/14/original.jpg"),0)
v=[]
for pad in [0,.25,.5]:
 for cy in [0,.15,.25]:
  for pitch in [15.5,16]:
   x=round(447-pad*pitch); y=round(284+(cy-.6)*26)
   g=cv2.cvtColor(a[y:y+31,x:round(447+6.1*pitch)],6)
   edge=round(447+5*pitch)-x
   g[:,edge:]=255-g[:,edge:]
   b=cv2.resize(g,(240,72),interpolation=2)
   v.extend([cv2.cvtColor(b,8),cv2.cvtColor(cv2.equalizeHist(b),8)])
res=RapidOCR().recognize_txt(v)
print(list(zip(res.txts,res.scores)))
