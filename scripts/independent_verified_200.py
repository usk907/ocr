"""Separate local OpenOCR evidence, never approval and no service/model changes."""
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from verified_200_dataset import ROOT, OUT, read_json, atomic_json, export, hash_bytes
sys.path.insert(0,str(ROOT))
from analysis.recognition import OpenOCRRecognizer
from analysis.dashboard import parse_reading

MODEL=ROOT/'experiments/specialized_ocr/openocr_rec_model.onnx'
DICT=ROOT/'experiments/specialized_ocr/openocr_dict.txt'
LOG=OUT/'independent_ocr.jsonl'


def tight_regions(row,crop):
    evidence=row['evidence']; detections=[]
    for variant in evidence['crop_ocr']:
        for d in variant['detections']:
            p=d['numeric_parse']
            if not p or p['field'] not in (None,'odometer') or len(p['digits'].replace('.',''))<3:continue
            detections.append((variant['method'],d,p))
    detections.sort(key=lambda t:(t[2]['field']!='odometer',t[2]['digits']!=row['ocr_proposal'],not t[2]['unit'],t[2]['digits']))
    seen=set();result=[];h,w=crop.shape[:2]
    for method,d,p in detections:
        if p['digits'] in seen:continue
        box=np.asarray(d['box']);x1,y1=box.min(axis=0);x2,y2=box.max(axis=0);pad=max(2,.2*min(x2-x1,y2-y1));x1=max(0,int(x1-pad));y1=max(0,int(y1-pad));x2=min(w,int(x2+pad+1));y2=min(h,int(y2+pad+1))
        if x2<=x1 or y2<=y1:continue
        roi=crop[y1:y2,x1:x2]
        if roi.shape[0]>roi.shape[1]*1.3:roi=cv2.rotate(roi,cv2.ROTATE_90_CLOCKWISE)
        result.append((roi,{'source':'RapidOCR crop text region','rapid_text':d['text'],'rapid_digits':p['digits'],'rapid_variant':method,'box_xyxy':[x1,y1,x2,y2]}));seen.add(p['digits'])
        if len(result)>=3:break
    if not result and w/h>=1.4 and not evidence['crop_geometry']['source'].startswith('full image fallback'):
        result.append((crop,{'source':'entire tentative display crop','rapid_text':None,'rapid_digits':None,'box_xyxy':[0,0,w,h]}))
    return result


def execute():
    recognizer=OpenOCRRecognizer(MODEL,DICT)
    prior=[json.loads(s) for s in LOG.read_text(encoding='utf8').splitlines() if s] if LOG.exists() else []
    done={r['sha256'] for r in prior}
    (OUT/'recognition_crops').mkdir(exist_ok=True)
    atomic_json(OUT/'independent_metadata.json',{'model':str(MODEL.relative_to(ROOT)),'sha256':hash_bytes(MODEL),'method':'separate OpenOCR CTC recognition-only, at most three OCR-derived text regions per image; no production integration, no automatic approval'})
    last_progress=time.monotonic()
    with LOG.open('a',encoding='utf8') as stream:
        while True:
            rows=read_json(OUT/'annotations.json')
            for row in rows:
                if not row['ocr_complete'] or row['sha256'] in done:continue
                crop=cv2.imread(str(OUT/row['crop_path'])); regions=tight_regions(row,crop); outputs=[]
                start=time.perf_counter()
                if regions:
                    recognized=recognizer.recognize([roi for roi,_ in regions])
                    for index,((roi,meta),read) in enumerate(zip(regions,recognized)):
                        path=OUT/'recognition_crops'/f'{row["id"]}_{index}.jpg';cv2.imwrite(str(path),roi)
                        parsed=parse_reading(read['text']);outputs.append({**meta,'recognizer_text':read['text'],'recognizer_confidence':read['confidence'],'min_character_confidence':read['minCharacterConfidence'],'characters':read['characters'],'parsed':parsed,'region_path':str(path.relative_to(OUT))})
                result={'id':row['id'],'sha256':row['sha256'],'image':row['image'],'status':'evaluated' if outputs else 'no_suitable_text_region','outputs':outputs,'ms':round((time.perf_counter()-start)*1000,2)}
                stream.write(json.dumps(result,ensure_ascii=False)+'\n');stream.flush();done.add(row['sha256']);last_progress=time.monotonic()
                print(len(done),len(rows),row['image'],result['status'],flush=True)
            if len(done)==len(rows):break
            if time.monotonic()-last_progress>240:raise RuntimeError('Waiting for local V2 checkpoint; rerun to resume')
            time.sleep(10)


def merge():
    rows=read_json(OUT/'annotations.json'); evidence={r['sha256']:r for r in map(json.loads,LOG.read_text(encoding='utf8').splitlines())}
    if any(not r['ocr_complete'] for r in rows) or len(evidence)!=len(rows):raise ValueError('Complete both passes before merge')
    for row in rows:
        ext=evidence[row['sha256']];e=row['evidence'];e['independent_recognition']=ext
        agreeing=[];disagreeing=[]
        for r in ext['outputs']:
            p=r['parsed']
            if not p or p['field'] not in (None,'odometer'):continue
            value=p['digits'];rapid=r['rapid_digits']
            if rapid is not None and value==rapid:agreeing.append(value)
            elif rapid is not None and value!=rapid:disagreeing.append({'rapid':rapid,'openocr':value})
        e['independent_agreement_strings']=sorted(set(agreeing));e['independent_disagreements']=disagreeing
        flags=e['risk_flags']
        if disagreeing and 'independent_recognizer_disagreement' not in flags:flags.append('independent_recognizer_disagreement')
        if row['ocr_proposal'] is None and len(set(agreeing))==1:
            value=agreeing[0]
            if value not in e['explicit_trip_values']:
                row['ocr_proposal']=value;e['proposal_source']='matching RapidOCR crop and independent OpenOCR text region (human review required)';row['confidence']['independent_agreement']=True
        if row['review_status'] not in ('human_verified','unreadable') and disagreeing:row['review_status']='needs_review'
    atomic_json(OUT/'annotations.json',rows);export(rows)
    print('Merged',len(rows),'independent records')

if __name__=='__main__':
    if '--merge' in sys.argv:merge()
    else:execute()
