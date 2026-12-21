import cv2,numpy as np
for i,rot in [(14,0),(59,2),(44,0),(34,None)]:
 a=cv2.imread(f"benchmarks/faulty_odo_analysis/debug_images/{i:02}/original.jpg")
 if rot!=None:a=cv2.rotate(a,rot)
 g=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
 print(i)
 for t in [30,45,60]:
  m=cv2.inRange(g,0,int(np.percentile(g,t)))
  m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,5),np.uint8))
  print(t,[(x,y,w,h) for x,y,w,h in map(cv2.boundingRect,cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]) if 2<w/h<9 and w>55])

