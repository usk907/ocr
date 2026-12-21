import cv2,numpy as np,sys
from pathlib import Path
d=Path(__file__).parent
files=(d/'validation.txt').read_text().splitlines()
idx=int(sys.argv[1])
out=np.zeros((8*158,2*500,3),np.uint8)
for j,spec in enumerate(sys.argv[2:]):
 x,y,ang,w=map(int,spec.split(','))
 img=cv2.imread(files[idx*16+j])
 scale=max(img.shape[:2])/360
 m=cv2.getRotationMatrix2D((x*scale,y*scale),ang,420/(scale*w))
 m[:,2]+=[250-x*scale,79-y*scale]
 a=cv2.warpAffine(img,m,(500,158),flags=cv2.INTER_CUBIC)
 cv2.putText(a,str(idx*16+j+1),(0,26),0,.8,(0,0,255),2)
 out[j//2*158:j//2*158+158,j%2*500:j%2*500+500]=a
cv2.imwrite(str(d/f'visual{idx}.jpg'),out)
