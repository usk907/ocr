"""Explicit local-artifact model adapters. Importing this module starts no models."""
from pathlib import Path
import os
from typing import Protocol
from types import SimpleNamespace
import cv2
import numpy as np

class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list[dict]: ...

class Recognizer(Protocol):
    def recognize(self, crops: list[np.ndarray]): ...

def local_file(path):
    p=Path(path).expanduser().resolve()
    if not p.is_file(): raise FileNotFoundError(f'Explicit local artifact required: {p}')
    return str(p)

class RapidAdapter:
    def __init__(self, det_path, rec_path, cls_path):
        from rapidocr import RapidOCR
        # Supply every model locally, including the initialized but disabled classifier.
        self.engine=RapidOCR(params={'Det.model_path':local_file(det_path),
            'Rec.model_path':local_file(rec_path),'Cls.model_path':local_file(cls_path)})
    def recognize(self,crops): return self.engine.recognize_txt(crops)
    def detect_recognize(self,image):
        r=self.engine(image,use_cls=False)
        if r.txts is None:return []
        return [{'text':str(t),'confidence':round(float(s),3),'box':np.asarray(b).tolist()}
                for b,t,s in zip(r.boxes,r.txts,r.scores)]

class YOLOAdapter:
    """Ultralytics local .pt or supported export. No implicit model-name download."""
    def __init__(self,path,confidence=0.35,iou=0.45,classes=(0,),device='cpu'):
        os.environ['YOLO_AUTOINSTALL']='False'
        os.environ['YOLO_OFFLINE']='True'
        from ultralytics import YOLO
        self.model=YOLO(local_file(path),task='detect')
        self.confidence,self.iou,self.classes,self.device=confidence,iou,list(classes),device
    def detect(self,image):
        r=self.model.predict(image,conf=self.confidence,iou=self.iou,classes=self.classes,
                             device=self.device,verbose=False,save=False)[0]
        if r.boxes is None:return []
        h,w=image.shape[:2]; result=[]
        for box,score in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()):
            l,t,r,b=box; l,t=max(0,int(l)),max(0,int(t));r,b=min(w,int(np.ceil(r))),min(h,int(np.ceil(b)))
            if r-l>=8 and b-t>=5:result.append({'box':[l,t,r-l,b-t],'score':float(score)})
        return sorted(result,key=lambda x:-x['score'])[:3]

class OpenOCRCTCAdapter:
    """Local ONNX CTC export; same normalization/decoding as local evaluate.py.

    This adapter requires B,T,C probabilities (or explicit logits) and one NCHW input.
    Other OpenOCR exports must implement Recognizer; they are not guessed.
    """
    def __init__(self,path,dictionary,height=48,min_width=320,output_kind='probabilities'):
        import onnxruntime as ort
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(local_file(path),sess_options=options,providers=['CPUExecutionProvider'])
        self.chars=['blank']+Path(local_file(dictionary)).read_text(encoding='utf-8').splitlines()+[' ']
        self.height,self.min_width,self.output_kind=height,min_width,output_kind
        if output_kind not in ('probabilities','logits'):raise ValueError('Specify probabilities or logits')
        if len(self.session.get_inputs())!=1:raise ValueError('Expected single-input NCHW CTC export')
    def recognize(self,crops):
        texts=[];scores=[]; meta=self.session.get_inputs()[0]
        for image in crops:
            h=meta.shape[2] if isinstance(meta.shape[2],int) else self.height
            w=meta.shape[3] if isinstance(meta.shape[3],int) else max(self.min_width,int(np.ceil(h*image.shape[1]/image.shape[0])))
            used=min(w,int(np.ceil(h*image.shape[1]/image.shape[0])))
            x=np.zeros((1,3,h,w),np.float32)
            x[0,:,:,:used]=(cv2.resize(image,(used,h)).astype('float32')/127.5-1).transpose(2,0,1)
            y=self.session.run(None,{meta.name:x})[0]
            if y.ndim!=3 or y.shape[0]!=1 or y.shape[-1]!=len(self.chars):raise ValueError('CTC output/dictionary mismatch')
            if self.output_kind=='logits':
                y=np.exp(y-y.max(-1,keepdims=True)); y/=y.sum(-1,keepdims=True)
            elif not np.isfinite(y).all() or y.min()<0 or y.max()>1:
                raise ValueError('Output is not probabilities; configure logits explicitly')
            ids=y[0].argmax(1); prev=-1; text=''; retained=[]
            for i,prob in zip(ids,y[0].max(1)):
                if i and i!=prev:text+=self.chars[i];retained.append(float(prob))
                prev=i
            texts.append(text);scores.append(float(np.mean(retained)) if retained else 0.)
        return SimpleNamespace(txts=texts,scores=scores)
