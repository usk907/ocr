"""All annotations use unmodified-file pixel-edge coordinates, before EXIF."""
import math
import numpy as np
import cv2
from PIL import Image

def exif_matrix(w,h,orientation=1):
    matrices={1:[[1,0,0],[0,1,0],[0,0,1]],2:[[-1,0,w],[0,1,0],[0,0,1]],
        3:[[-1,0,w],[0,-1,h],[0,0,1]],4:[[1,0,0],[0,-1,h],[0,0,1]],
        5:[[0,1,0],[1,0,0],[0,0,1]],6:[[0,-1,h],[1,0,0],[0,0,1]],
        7:[[0,-1,h],[-1,0,w],[0,0,1]],8:[[0,1,0],[-1,0,w],[0,0,1]]}
    return np.array(matrices.get(orientation,matrices[1]),float)

def points(q,m):
    a=np.c_[np.asarray(q,float),np.ones(len(q))]@np.asarray(m).T
    return a[:,:2]/a[:,2,None]

def transform(w,h,exif=1,orientation=0,fine_angle=0):
    e=exif_matrix(w,h,exif);a=math.radians(orientation+fine_angle)
    rotation=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1.]])
    m=rotation@e;corners=points([[0,0],[w,0],[w,h],[0,h]],m);lo=corners.min(0);hi=corners.max(0)
    m[:2,2]-=lo
    return m,(max(1,math.ceil(hi[0]-lo[0]-1e-8)),max(1,math.ceil(hi[1]-lo[1]-1e-8)))

def load_raw(path):
    with Image.open(path) as image:return np.array(image.convert('RGB'))

def render(raw,m,size):
    # Convert edge-coordinate homography into OpenCV pixel-center coordinates.
    plus=np.array([[1,0,.5],[0,1,.5],[0,0,1.]])
    minus=np.array([[1,0,-.5],[0,1,-.5],[0,0,1.]])
    return cv2.warpPerspective(raw,minus@m@plus,size,flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)

def quad_valid(q,w,h):
    a=np.asarray(q,float)
    return (a.shape==(4,2) and np.isfinite(a).all() and (a[:,0]>=0).all() and (a[:,0]<=w).all()
        and (a[:,1]>=0).all() and (a[:,1]<=h).all() and cv2.isContourConvex(a.astype(np.float32))
        and abs(cv2.contourArea(a.astype(np.float32)))>1)

def rectified_crop(image,q):
    q=np.asarray(q,np.float32)
    # Stored polygon has cyclic vertex order. Start at top-left after correction.
    q=q[np.argsort(np.arctan2(q[:,1]-q[:,1].mean(),q[:,0]-q[:,0].mean()))]
    q=np.roll(q,-int(np.argmin(q.sum(1))),axis=0)
    w=max(2,round(max(np.linalg.norm(q[1]-q[0]),np.linalg.norm(q[2]-q[3]))))
    h=max(2,round(max(np.linalg.norm(q[3]-q[0]),np.linalg.norm(q[2]-q[1]))))
    dest=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    return cv2.warpPerspective(image,cv2.getPerspectiveTransform(q,dest),(w,h))
