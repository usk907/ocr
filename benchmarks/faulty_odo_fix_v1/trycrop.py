import cv2,numpy as np
from rapidocr import RapidOCR
from pathlib import Path
d=Path(__file__).parent
engine=RapidOCR()
for n in ("14_2","44_0","59_0"):
 a=cv2.imread(str(d/(n+'.png')))
 h,w=a.shape[:2]
 g=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
 print(n, cv2.resize(g,(24,5),interpolation=3)[:,16:])
 v=[]
 for ang in [0,5]:
  b=cv2.warpAffine(a,cv2.getRotationMatrix2D((w/2,h/2),ang,1),(w,h),borderMode=1)
  for pad in (0,6,12):
   roi=b[pad:h-pad,round(.06*w):]
   gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
   for r in [roi,cv2.cvtColor(cv2.equalizeHist(gray),8),cv2.cvtColor(cv2.threshold(gray,0,255,8)[1],8)]:
    v.append(r)
 res=engine.recognize_txt(v)
 print([(x,round(y,2)) for x,y in zip(res.txts,res.scores)])
