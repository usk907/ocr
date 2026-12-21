"""Diagnostic-only tracking of OpenCV geometry; never changes array results."""
import cv2
import numpy as np
import weakref

class GeometryTrace:
    def __init__(self):self.maps={};self.originals={}
    def put(self,image,matrix):
        if image is not None:self.maps[id(image)]=(weakref.ref(image),np.asarray(matrix,np.float64))
    def get(self,image):
        if image is None:return None
        if id(image) in self.maps:
            reference,matrix=self.maps[id(image)]
            if reference() is image:return matrix
            del self.maps[id(image)]
        # A standard contiguous BGR/grayscale rectangular view has exact offsets.
        base=image.base
        if isinstance(base,np.ndarray) and base.ndim==image.ndim and base.shape[-1:]==image.shape[-1:] and base.strides==image.strides:
            m=self.get(base)
            if m is not None:
                delta=image.__array_interface__['data'][0]-base.__array_interface__['data'][0]
                y,remaining=divmod(delta,base.strides[0]);x=remaining//base.strides[1]
                return m@np.array([[1,0,x],[0,1,y],[0,0,1]],float)
        return None
    def __enter__(self):
        for name in ('imdecode','resize','rotate','warpAffine','warpPerspective','cvtColor','LUT','GaussianBlur','addWeighted','equalizeHist'):
            original=getattr(cv2,name);self.originals[name]=original
            def wrapped(*a,_name=name,_fn=original,**kw):
                result=_fn(*a,**kw)
                if _name=='imdecode':self.put(result,np.eye(3));return result
                src=a[0];m=self.get(src)
                if m is None:return result
                inverse=np.eye(3)
                if _name=='resize':
                    sx,sy=src.shape[1]/result.shape[1],src.shape[0]/result.shape[0]
                    inverse=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]])
                elif _name=='rotate':
                    from analysis.odometer_localization import rotation_matrix
                    code={cv2.ROTATE_90_CLOCKWISE:1,cv2.ROTATE_90_COUNTERCLOCKWISE:2,cv2.ROTATE_180:3}[a[1]]
                    forward,_=rotation_matrix(src.shape[1],src.shape[0],code);inverse=np.linalg.inv(forward)
                elif _name in ('warpAffine','warpPerspective'):
                    forward=np.asarray(a[1]);forward=np.vstack([forward,[0,0,1]]) if forward.shape==(2,3) else forward
                    inverse=forward if kw.get('flags',0)&cv2.WARP_INVERSE_MAP else np.linalg.inv(forward)
                self.put(result,m@inverse);return result
            setattr(cv2,name,wrapped)
        return self
    def __exit__(self,*args):
        for name,fn in self.originals.items():setattr(cv2,name,fn)
    def points(self,image,quad):
        m=self.get(image)
        if m is None:return None
        points=np.c_[np.asarray(quad),np.ones(len(quad))]@m.T
        return points[:,:2]/points[:,2,None]
