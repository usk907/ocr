"""Render review crops alongside the original photo for visual triage."""
from pathlib import Path
import sys,json
import cv2
import numpy as np
from verified_200_dataset import ROOT, OUT, read_json


def make_sheets():
    rows=read_json(OUT/'annotations.json');target=OUT/'inspection_sheets';target.mkdir(exist_ok=True)
    # Fixed membership by list index, so marks from a sheet stay reproducible.
    W,H=420,245
    def contained(image,w,h):
        ih,iw=image.shape[:2];scale=min(w/iw,h/ih);return cv2.resize(image,(max(1,round(iw*scale)),max(1,round(ih*scale))))
    for start in range(0,len(rows),16):
        batch=rows[start:start+16]
        if not all(row['ocr_complete'] for row in batch):continue
        tiles=[]
        for i,row in enumerate(batch):
            panel=np.full((H,W,3),30,np.uint8)
            cv2.putText(panel,f'{start+i+1:03d} {row["image"]}',(8,16),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(panel,f'V2:{row["evidence"]["baseline_prediction"] or "missing"}  Proposal:{row["ocr_proposal"] or "missing"}',(8,34),cv2.FONT_HERSHEY_SIMPLEX,.44,(205,225,245),1,cv2.LINE_AA)
            original=contained(cv2.imread(str(ROOT/row['image_path'])),136,H-65)
            crop=contained(cv2.imread(str(OUT/row['crop_path'])),W-150,H-65)
            panel[40:40+original.shape[0],4:4+original.shape[1]]=original
            panel[40:40+crop.shape[0],145:145+crop.shape[1]]=crop
            cv2.putText(panel,row['review_status']+' / '+row['odometer_type'].split('_')[0],(8,H-10),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA)
            tiles.append(panel)
        while len(tiles)%4:tiles.append(np.full((H,W,3),30,np.uint8))
        cv2.imwrite(str(target/f'{start+1:03d}-{start+len(batch):03d}.jpg'),np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))

if __name__=='__main__':make_sheets()
