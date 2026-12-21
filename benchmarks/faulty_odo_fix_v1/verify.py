from pathlib import Path
import cv2,numpy as np
D=Path(__file__).parent
rows=[]
for i in [1,16,30,31,32,40,49,50,51,52,79,80,94,97,98,103,113,114]:
 j=(i-1)%16
 y=j//2*158;x=j%2*500
 a=cv2.imread(str(D/f"visual{(i-1)//16}.jpg"),0)[y:y+158,x+42:x+490]
 if i in (30,31,32):a=cv2.rotate(a,1)
 lo,hi=np.percentile(a,[3,97])
 b=np.clip((a.astype(float)-lo)*255/(hi-lo),0,255).astype('uint8')
 cv2.putText(b,str(i),(0,24),0,.7,255,2)
 rows.append(b)
out=np.vstack([np.hstack(rows[i:i+3]) for i in range(0,len(rows),3)])
cv2.imwrite(str(D/'check.jpg'),out)
