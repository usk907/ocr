"""Run unchanged V2 and two separately preprocessed local crop OCR passes, resumably."""
import copy
import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path
import sys

import cv2
import numpy as np
from fastapi.testclient import TestClient

from verified_200_dataset import ROOT, OUT, read_json, atomic_json, export
sys.path.insert(0,str(ROOT))
FLAGS=('OCR_V2_VERIFY_EARLY_EXIT','OCR_V2_PADDED_REGIONS','OCR_V2_DECIMAL_REVIEW','OCR_V2_EXCLUDE_DIAL_TICKS','OCR_DETECTOR_PREFILTER','OCR_V2_REUSE_EMPTY_DETECTIONS','OCR_V2_LAZY_ROTATIONS','OCR_HYBRID_SHADOW','OCR_NUMERIC_DISTINCT_EVIDENCE')
for flag in FLAGS:os.environ[flag]='0'
os.environ['OCR_DISPLAY_MODEL']=str(ROOT/'runs/odo_detector/weights/best.onnx')
os.environ['OCR_DISABLE_DETECTOR']='0'
import main as service
import analysis.pipeline as pipeline
from analysis.dashboard import parse_reading


def approved_boxes():
    boxes={}
    p=ROOT/'training/detector_dataset_v2/export_manifest.csv'
    if p.exists():
        with p.open(encoding='utf8') as stream:
            for r in csv.DictReader(stream):
                if r['approved_by_human']=='True' and r['source']=='internal_human_approved':
                    boxes[r['sha256']]={'box':json.loads(r['bbox_xyxy']),'dimensions':[int(r['width']),int(r['height'])],'source':'human-approved detector export'}
    p=ROOT/'training/detector_test_review/v20261222T132417126530Z/reviewed/report.json'
    if p.exists():
        for r in read_json(p)['images']:
            if r.get('reviewer_approved') and r.get('boundary_confirmed') and r.get('final_box'):
                boxes[r['source_sha256']]={'box':r['final_box'],'dimensions':r['dimensions'],'source':'human-corrected detector test review'}
    return boxes


def public_candidate(response):
    return response.get('extractedData',{}).get('odometer') or next((r for r in response.get('candidateParameters',[]) if r['field']=='odometer'),{})


def digits_of(item):
    digits=item.get('digits')
    if digits is None and item.get('value') is not None:digits=str(item['value'])
    return digits if isinstance(digits,str) and re.fullmatch(r'[0-9]+(?:\.[0-9]+)?',digits) else None


def crop_for(row,image,raw,chosen,approved):
    height,width=image.shape[:2]
    matches=[raw['rawOcr'][i] for i in chosen.get('rawIndices',[]) if i<len(raw['rawOcr'])]
    ref=max(matches,key=lambda r:r['confidence']) if matches else None
    if ref is None:
        eligible=[o for o in raw['rawOcr'] if (p:=parse_reading(o['text'])) and p['field'] in (None,'odometer') and len(p['digits'].replace('.',''))>=3]
        # Geometry fallback: explicit label or observed distance unit is preferred, then recognition confidence.
        if eligible:ref=max(eligible,key=lambda o:(parse_reading(o['text'])['field']=='odometer',bool(parse_reading(o['text'])['unit']),o['confidence']))
    human=approved.get(row['sha256'])
    if human:
        x1,y1,x2,y2=human['box'];w,h=human['dimensions']
        if abs((w/h)/(width/height)-1)<.02:
            bounds=[x1*width/w,y1*height/h,x2*width/w,y2*height/h];source=human['source']
        else:human=None
    if not human:
        if ref:
            points=np.asarray(ref['originalBox']); lo=points.min(axis=0);hi=points.max(axis=0);bounds=[*lo,*hi];source='padded OCR proposal (unverified display location)'
        elif raw['displayDetections']:
            x,y,w,h=raw['displayDetections'][0]['box'];bounds=[x,y,x+w,y+h];source='production detector proposal (unverified display location)'
        else:
            bounds=[0,0,width,height];source='full image fallback (no reliable localization)'
    x1,y1,x2,y2=map(float,bounds); bw=max(1,x2-x1);bh=max(1,y2-y1)
    # Add room for digits omitted at either end and labels outside the current OCR box.
    pad=max(8,min(bw,bh)*(.22 if human else .9));px=max(pad,bw*.12);py=max(pad,bh*.12)
    x1=max(0,int(np.floor(x1-px)));y1=max(0,int(np.floor(y1-py)));x2=min(width,int(np.ceil(x2+px)));y2=min(height,int(np.ceil(y2+py)))
    if x2<=x1 or y2<=y1:x1,y1,x2,y2=0,0,width,height;source='full image fallback (invalid bounds)'
    frame=image[y1:y2,x1:x2].copy(); orientation=0
    if ref is not None:
        points=np.asarray(ref['originalBox']); direction=points[1]-points[0];angle=np.degrees(np.arctan2(direction[1],direction[0]));orientation=int(round(angle/90))*90%360
    elif frame.shape[0]>1.35*frame.shape[1]:orientation=90
    rotation={90:cv2.ROTATE_90_COUNTERCLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_CLOCKWISE}.get(orientation)
    if rotation is not None:frame=cv2.rotate(frame,rotation)
    # Oversampling enhances the review image without changing source geometry.
    scale=min(3.0,1000/max(frame.shape[:2])); frame=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC if scale>1 else cv2.INTER_AREA)
    path=OUT/'crops'/f'{row["id"]}.jpg';path.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(path),frame):raise IOError('Could not save crop '+str(path))
    return frame,{'source':source,'original_box_xyxy':[x1,y1,x2,y2],'orientation_degrees_ccw':orientation,'analyzer_dimensions':[width,height],'entire_display_verified':False if not human else None,'crop_clamped_to_image_edge':x1==0 or y1==0 or x2==width or y2==height},str(path.relative_to(OUT))


def crop_observations(frame):
    lab=cv2.cvtColor(frame,cv2.COLOR_BGR2LAB);l,a,b=cv2.split(lab);l=cv2.createCLAHE(clipLimit=2.2,tileGridSize=(8,8)).apply(l)
    enhanced=cv2.cvtColor(cv2.merge((l,a,b)),cv2.COLOR_LAB2BGR)
    outputs=[]
    for name,image in [('padded_crop_raw',frame),('padded_crop_clahe',enhanced)]:
        detections=service.run_ocr(image)
        for d in detections:
            d['numeric_parse']=parse_reading(d['text'])
        outputs.append({'method':name,'detections':detections})
    return outputs


def derive_proposal(baseline,internal,crop,geometry):
    values={};trip_values=set()
    for variant in crop:
        for d in variant['detections']:
            parsed=d['numeric_parse']
            if not parsed:continue
            s=parsed['digits']; field=parsed['field']
            if field and field.startswith('trip'):
                trip_values.add(s);continue
            if len(s.replace('.',''))<3 and field!='odometer':continue
            info=values.setdefault(s,{'passes':set(),'explicit_odo':False,'observed_unit':False,'scores':[]})
            info['passes'].add(variant['method']);info['explicit_odo']|=field=='odometer';info['observed_unit']|=bool(parsed['unit']);info['scores'].append(d['confidence'])
    for info in values.values():info['passes']=sorted(info['passes'])
    explicit=[s for s,v in values.items() if v['explicit_odo']]
    corroborated=[s for s,v in values.items() if len(v['passes'])>=2 and s not in trip_values]
    baseline_pred=digits_of(baseline);proposed=baseline_pred;source='unchanged V2 public odometer proposal' if proposed else None
    if not proposed and len(explicit)==1 and explicit[0] not in trip_values:proposed=explicit[0];source='explicit odometer-labelled crop proposal'
    if not proposed and len(corroborated)==1 and geometry['source']!='full image fallback (no reliable localization)':proposed=corroborated[0];source='two crop preprocessing observations (unverified field identity)'
    alternatives={digits_of(c) for c in internal if c.get('field')=='odometer' and not c.get('suppressed') and digits_of(c)}
    comparable=set(corroborated)|set(explicit)|alternatives
    conflicts=sorted(s for s in comparable if proposed and s!=proposed)
    risks=[]
    if not proposed:risks.append('no_reliable_mileage_proposal')
    if proposed and baseline_pred not in (None,proposed):risks.append('full_crop_disagreement')
    if proposed and proposed not in values:risks.append('crop_did_not_repeat_proposal')
    if conflicts:risks.append('competing_mileage_strings')
    if proposed and any(s.replace('.','')==proposed.replace('.','') and s!=proposed for s in conflicts):risks.append('decimal_position_disagreement')
    if proposed and any(s.replace('.','').endswith(proposed.replace('.','')) and len(s.replace('.',''))>len(proposed.replace('.','')) for s in conflicts):risks.append('possible_missing_leading_digits')
    if proposed in trip_values:risks.append('trip_label_conflict')
    if geometry['source'].startswith('full image fallback'):risks.append('no_reliable_localization')
    if geometry['crop_clamped_to_image_edge']:risks.append('crop_touches_image_edge')
    confidence={'v2_heuristic':baseline.get('confidence'),'v2_recognition':baseline.get('recognitionScore'),'crop_scores':values.get(proposed,{}).get('scores',[]),'crop_agreement_passes':len(values.get(proposed,{}).get('passes',[]))}
    return proposed,source,confidence,{'crop_numeric_candidates':values,'explicit_trip_values':sorted(trip_values),'competing_mileage_strings':conflicts,'risk_flags':risks}


def main():
    rows=read_json(OUT/'annotations.json'); approved=approved_boxes(); analyzer=service.registry.get('dashboard');original_analyze=analyzer.analyze;original_finalize=pipeline.finalize
    captured={}
    def finalize(result):
        captured['all_candidates']=copy.deepcopy(result['candidateParameters'])
        return original_finalize(result)
    def analyze(image):
        captured['image']=image;captured['raw']=original_analyze(image);return captured['raw']
    analyzer.analyze=analyze;pipeline.finalize=finalize
    meta={'transport':'real local V2 ASGI HTTP endpoint','checkpoint':str(service._model.relative_to(ROOT)),'checkpoint_sha256':hashlib.sha256(service._model.read_bytes()).hexdigest(),'disabled_flags':list(FLAGS),'crop_methods':['raw padded crop','CLAHE luminance padded crop'],'independence':'Both variants use the same RapidOCR model; preprocessing disagreement is diagnostic and never human verification.'}
    atomic_json(OUT/'ocr_run_metadata.json',meta)
    headers={'X-API-Key':service.verify_api_key.__globals__.get('OCR_API_KEY','')} if service.verify_api_key.__globals__.get('OCR_API_KEY') else {}
    with TestClient(service.app) as client:
        for i,row in enumerate(rows):
            if row['ocr_complete']:continue
            try:
                data=(ROOT/row['image_path']).read_bytes();assert hashlib.sha256(data).hexdigest()==row['sha256']
                captured.clear();start=time.perf_counter();http=client.post('/v2/analyze',files={'file':(row['image'],data,'image/jpeg')},headers=headers);elapsed=round((time.perf_counter()-start)*1000,2);http.raise_for_status()
                response=http.json();raw=captured['raw']; baseline=public_candidate(response); all_candidates=captured['all_candidates']; chosen=next((c for c in raw['candidateParameters'] if c.get('field')=='odometer'),{})
                frame,geometry,crop_path=crop_for(row,captured['image'],raw,chosen,approved)
                start=time.perf_counter();crop=crop_observations(frame);crop_ms=round((time.perf_counter()-start)*1000,2)
                proposed,source,confidence,diagnostics=derive_proposal(baseline,all_candidates,crop,geometry)
                row.update(ocr_proposal=proposed,confidence=confidence,crop_path=crop_path,ocr_complete=True,evidence={'proposal_source':source,'baseline_prediction':digits_of(baseline),'endpoint_ms':elapsed,'http_status':http.status_code,'accepted':response['odometerAccepted'],'redo':response['redoRequired'],'decision':response['odometerDecision'],'public_candidate':baseline,'all_v2_candidates':all_candidates,'full_raw_ocr':raw['rawOcr'],'detector_boxes':raw['displayDetections'],'crop_geometry':geometry,'crop_ocr':crop,'crop_ms':crop_ms,**diagnostics})
                if row['review_status'] not in ('human_verified','unreadable'):
                    row['review_status']='ai_proposed' if proposed and not diagnostics['risk_flags'] and confidence['crop_agreement_passes']>=2 else 'needs_review'
                print(i+1,len(rows),row['image'],row['review_status'],row['ocr_proposal'],elapsed,flush=True)
            except Exception as error:
                row['ocr_error']=str(error);print('ERROR',row['image'],type(error).__name__,str(error),flush=True)
            atomic_json(OUT/'annotations.json',rows)
            if (i+1)%10==0:export(rows)
    export(rows)

if __name__=='__main__':main()
