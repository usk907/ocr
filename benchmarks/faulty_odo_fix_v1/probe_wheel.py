import cv2,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from analysis.decimal_wheel import analyze_decimal_wheel
d=Path(__file__).parent
for n in ('44_0','59_0','14_2'):
 a=cv2.imread(str(d/(n+'.png')))
 h,w=a.shape[:2]
 for l,r in [(0,1),(.04,.91),(.04,.9),(0,.91),(.05,.94),(.06,.98)]:
  res=analyze_decimal_wheel(a,[[l*w,0],[r*w,0],[r*w,h],[l*w,h]])
  print(n,l,r,res['status'],res['decimalScore'])

