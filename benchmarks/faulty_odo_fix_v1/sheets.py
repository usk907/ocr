from pathlib import Path
import cv2,numpy as np
D=Path(__file__).parent
for i,p in enumerate((D/'validation.txt').read_text().splitlines()):
 if i%16==0:canvas=np.zeros((1440,1440,3),np.uint8)
 a=cv2.imread(p)
 h,w=a.shape[:2]
 s=360/max(h,w)
 b=cv2.resize(a,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
 y,x=i%16//4*360,i%4*360
 canvas[y:y+b.shape[0],x:x+b.shape[1]]=b
 cv2.putText(canvas,str(i+1),(x+3,y+26),0,.8,(0,0,255),2)
 if i%16==15:cv2.imwrite(str(D/f'sheet{i//16}.jpg'),canvas)
