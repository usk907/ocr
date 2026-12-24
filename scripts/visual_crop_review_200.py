"""Re-read visibly mistaken or sideways crop regions without changing baseline results."""
import json
import math
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from verified_200_dataset import ROOT, OUT, read_json, atomic_json, export
sys.path.insert(0,str(ROOT))
from analysis.model_runtime import create_rapidocr
from analysis.dashboard import parse_reading
from analysis.recognition import OpenOCRRecognizer
from independent_verified_200 import tight_regions,MODEL,DICT

LOG=OUT/'visual_correction_evidence.jsonl'


def rotate_bound(img,angle):
    angle=angle%360
    if angle==0:return img
    if angle in (90,180,270):return cv2.rotate(img,{90:cv2.ROTATE_90_COUNTERCLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_CLOCKWISE}[angle])
    h,w=img.shape[:2];mat=cv2.getRotationMatrix2D((w/2,h/2),angle,1);c=abs(mat[0,0]);s=abs(mat[0,1]);nw=math.ceil(h*s+w*c);nh=math.ceil(h*c+w*s);mat[0,2]+=nw/2-w/2;mat[1,2]+=nh/2-h/2
    return cv2.warpAffine(img,mat,(nw,nh),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)


def extract(rapid,img):
    result=rapid(img,use_cls=False)
    if not result.txts:return []
    return [{'text':str(t),'confidence':round(float(s),3),'box':b.tolist(),'numeric_parse':parse_reading(str(t))} for b,t,s in zip(result.boxes,result.txts,result.scores)]


def execute():
    from hashlib import sha256
    actions=read_json(OUT/'visual_inspection_actions.json')['actions']; rows=read_json(OUT/'annotations.json');done={x['image'] for x in map(json.loads,LOG.read_text(encoding='utf8').splitlines())} if LOG.exists() else set()
    rapid=create_rapidocr();openocr=OpenOCRRecognizer(MODEL,DICT);target=OUT/'visual_crops';target.mkdir(exist_ok=True)
    with LOG.open('a',encoding='utf8') as stream:
        for row in rows:
            action=actions.get(row['image'])
            if not action or not row['ocr_complete'] or row['image'] in done or not ('bounds' in action or 'rotate_existing' in action):continue
            if 'bounds' in action:
                img=cv2.imread(str(ROOT/row['image_path']));h,w=img.shape[:2];b=action['bounds'];x1,y1,x2,y2=int(b[0]*w),int(b[1]*h),math.ceil(b[2]*w),math.ceil(b[3]*h);crop=img[y1:y2,x1:x2];crop=rotate_bound(crop,action.get('rotate_ccw',0));geometry={'source':'AI visual display location (unverified geometry)' if not action.get('approved_geometry_ref') else 'human-approved display box with AI visual padding/orientation','bounds_xyxy':[x1,y1,x2,y2],'orientation_degrees_ccw':action.get('rotate_ccw',0)}
            else:
                crop=cv2.imread(str(OUT/row['crop_path']));crop=rotate_bound(crop,action['rotate_existing']);geometry={'source':'AI visual orientation correction of initial crop','prior_crop_path':row['crop_path'],'orientation_degrees_ccw':action['rotate_existing']}
            scale=min(4.0,1000/max(crop.shape[:2]));crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC if scale>1 else cv2.INTER_AREA)
            path=target/f'{row["id"]}.jpg';cv2.imwrite(str(path),crop)
            lab=cv2.cvtColor(crop,cv2.COLOR_BGR2LAB);l,a,b=cv2.split(lab);l=cv2.createCLAHE(clipLimit=2.2,tileGridSize=(8,8)).apply(l);enh=cv2.cvtColor(cv2.merge((l,a,b)),cv2.COLOR_LAB2BGR)
            outputs=[{'method':'corrected_crop_raw','detections':extract(rapid,crop)},{'method':'corrected_crop_clahe','detections':extract(rapid,enh)}]
            temp={**row,'evidence':{**row['evidence'],'crop_ocr':outputs,'crop_geometry':geometry}};regions=tight_regions(temp,crop);independent=[]
            if regions:
                for (roi,meta),r in zip(regions,openocr.recognize([roi for roi,_ in regions])):independent.append({**meta,'text':r['text'],'confidence':r['confidence'],'parsed':parse_reading(r['text'])})
            rec={'image':row['image'],'sha256':row['sha256'],'crop_path':str(path.relative_to(OUT)),'geometry':geometry,'crop_ocr':outputs,'independent':independent}
            stream.write(json.dumps(rec,ensure_ascii=False)+'\n');stream.flush()
            print(row['image'],json.dumps([(x['text'],x['confidence']) for v in outputs for x in v['detections']],ensure_ascii=True),flush=True)


def merge():
    rows=read_json(OUT/'annotations.json'); actions=read_json(OUT/'visual_inspection_actions.json')['actions'];reports={r['image']:r for r in map(json.loads,LOG.read_text(encoding='utf8').splitlines())} if LOG.exists() else {}
    if not all(r['ocr_complete'] for r in rows):raise ValueError('Wait for the baseline OCR checkpoint to finish')
    for row in rows:
        e=row['evidence'];flags=e['risk_flags'];action=actions.get(row['image']);prediction=row['ocr_proposal'];public=e['public_candidate'];typ=row['odometer_type']
        if prediction and typ=='analog_odometer' and ('.' not in prediction or public.get('decimalStatus')=='ambiguous'):
            flags.append('mechanical_precision_or_partial_wheel_review')
        if prediction and typ=='digital_odometer' and '.' in prediction and not public.get('unit'):
            flags.append('digital_decimal_field_identity_review')
        if any(c.get('suspectedIncomplete') for c in e['all_v2_candidates'] if c.get('field')=='odometer' and not c.get('suppressed')):flags.append('v2_incomplete_evidence')
        if any(c.get('hasUnclippedConflict') or c.get('unresolvedConflict') for c in e['all_v2_candidates'] if c.get('field')=='odometer' and not c.get('suppressed')):flags.append('v2_conflicting_candidate_evidence')
        if action:
            e['visual_inspection']={**action,'source':'AI visual inspection, unapproved','original_proposal':prediction}
            flags.append('visual_review_required')
            if row['image'] in reports:
                rec=reports[row['image']];e['visual_correction']=rec;e['previous_crop_geometry']=e['crop_geometry'];e['previous_crop_path']=row['crop_path'];e['crop_geometry']=rec['geometry'];row['crop_path']=rec['crop_path']
                values={};explicit=set();trip=set()
                for v in rec['crop_ocr']:
                    for d in v['detections']:
                        p=d['numeric_parse']
                        if not p:continue
                        if p['field'] and p['field'].startswith('trip'):trip.add(p['digits']);continue
                        if len(p['digits'].replace('.',''))<3:continue
                        values.setdefault(p['digits'],set()).add(v['method'])
                        if p['field']=='odometer':explicit.add(p['digits'])
                independent={r['parsed']['digits'] for r in rec['independent'] if r['parsed'] and r['parsed']['field'] in (None,'odometer')}
                accepted_review_strings={s for s,passes in values.items() if (len(passes)>=2 or s in independent or s in explicit) and s not in trip};visual=action.get('visual_candidate')
                full_matches=[o['text'] for o in e['full_raw_ocr']
                              if (parsed:=parse_reading(o['text'])) and parsed['field'] in (None,'odometer') and parsed['digits']==visual]
                # Independently inspected location can resolve a field confusion, but no
                # visual-only string becomes an OCR proposal without actual matching OCR.
                proposal=visual if visual and (visual in values or full_matches) and visual not in trip else next(iter(accepted_review_strings)) if len(accepted_review_strings)==1 else None
                if action.get('withhold_due_to_occlusion'):
                    proposal=None
                if action.get('reject_previous') or visual and proposal==visual:
                    e['previous_ocr_proposal']=prediction
                    row['ocr_proposal']=proposal
                    e['proposal_source']=('AI visual location and full-image OCR agreement' if proposal==visual and visual not in values and full_matches else 'AI visual crop correction with actual crop OCR support') if proposal else 'previous proposal withheld after visual field/orientation review'
                    row['confidence']['corrected_crop_support']=len(values.get(proposal,set()))
                    row['confidence']['corrected_independent_agreement']=proposal in independent if proposal else False
                elif prediction is None and proposal:
                    row['ocr_proposal']=proposal;e['proposal_source']='AI visual crop correction with actual crop OCR support'
        e['risk_flags']=sorted(set(flags))
        if row['review_status'] not in ('human_verified','unreadable') and e['risk_flags']:row['review_status']='needs_review'
    atomic_json(OUT/'annotations.json',rows);export(rows)
    print('Applied inspection notes',len(actions),'visual crops',len(reports),flush=True)

if __name__=='__main__':
    if '--merge' in sys.argv:merge()
    else:execute()
