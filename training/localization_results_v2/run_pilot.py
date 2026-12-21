"""OCR box pilot. OCR runs only on the explicitly selected ten pilot images."""
from pathlib import Path
from datetime import datetime, timezone
import json,re,csv,time,hashlib
import cv2,numpy as np
import sys
from rapidocr import RapidOCR
PROJECT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(PROJECT))
from analysis.odometer_localization import rotation_matrix,inverse_transform_points
ROOT=PROJECT/'training'; OUT=ROOT/'localization_results_v2'; ANNP=ROOT/'annotations'/'annotations.json'
# Candidate pool comes from pre-existing benchmark sets, but label names only as provisional.
SETS={'mechanical':['od1.jpg','od32.jpg','ODO V 1.jpg','ODO V 14.jpg','odo_0056.jpg'],
      'digital':['od15.jpg','ODO V 10.jpg','ODO V 17.jpg','ODO V 6.jpg','ODO VIK 040.jpg']}
DATA=json.loads(ANNP.read_text(encoding='utf-8')); byname={x['file']:x for x in DATA['items']}
for names in SETS.values():
 for name in names:
  if name not in byname or not (ROOT/'original_images'/name).is_file():raise SystemExit(f'Pilot image unavailable: {name}')
ocr=RapidOCR()
def polygon_box(poly,w,h):
 p=np.asarray(poly,float).reshape(-1,2); x1=max(0.,float(p[:,0].min()));y1=max(0.,float(p[:,1].min()));x2=min(w,float(p[:,0].max()+1));y2=min(h,float(p[:,1].max()+1))
 if x2<=x1 or y2<=y1:return None
 return [round(x1,2),round(y1,2),round(x2,2),round(y2,2)]
def detect(frame):
 h,w=frame.shape[:2]; candidates=[]; all_det=[]; started=time.perf_counter()
 # OCR at native size and exact quarter-turns; inverse matrices map polygons to original coordinates.
 for ori in range(4):
  mat,size=rotation_matrix(w,h,ori)
  if ori==0:view=frame
  elif ori==1:view=cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE)
  elif ori==2:view=cv2.rotate(frame,cv2.ROTATE_180)
  else:view=cv2.rotate(frame,cv2.ROTATE_90_COUNTERCLOCKWISE)
  res=ocr(view)
  dets=[]
  if res.boxes is not None:
   for box,txt,conf in zip(res.boxes,res.txts,res.scores):
    poly=inverse_transform_points(np.asarray(box,float),mat)
    d={'text':str(txt),'confidence':float(conf),'box':poly.tolist(),'orientation':ori};dets.append(d)
  all_det.extend(dets)
  words=[d['text'].upper() for d in dets]
  for d in dets:
   txt=d['text'].strip(); up=txt.upper()
   if re.search(r'\bTR[I1L]?P\s*[AB]?\b',up) or re.search(r'\d\s*:\s*\d',txt) or re.search(r'KM\s*/\s*H|RPM|MPH',up):continue
   # A detection must contain a 4-7 digit run; punctuation/leading zeroes are retained.
   matches=list(re.finditer(r'(?<!\d)(\d{4,7}(?:[.,]\d{1,2})?)(?!\d)',txt))
   if not matches:continue
   token=max(matches,key=lambda m:len(re.sub(r'\D','',m.group(1)))).group(1)
   if len(re.sub(r'\D','',token))>8:continue
   box=polygon_box(d['box'],w,h)
   if not box:continue
   explicit=bool(re.search(r'ODO|TOTAL',up)); unit=bool(re.search(r'\b(?:KM|MI|MILES)\b',up))
   cx=(box[0]+box[2])/2;cy=(box[1]+box[3])/2;bh=box[3]-box[1]
   near=[]
   for l in dets:
    if l is d:continue
    lu=l['text'].upper()
    if not re.search(r'\b(?:ODO|ODOMETER|TOTAL|TRIP|KM|MI|MILES)\b',lu):continue
    lb=polygon_box(l['box'],w,h)
    if not lb:continue
    dist=((cx-(lb[0]+lb[2])/2)**2+(cy-(lb[1]+lb[3])/2)**2)**.5/max(bh,1)
    if dist<5:near.append((dist,lu))
   trip_near=any('TRIP' in u for _,u in near); semantic=explicit or any(('ODO' in u or 'TOTAL' in u) for _,u in near); unit_near=unit or any(('KM' in u or 'MI' in u) for _,u in near)
   if trip_near and not semantic: continue
   # uncalibrated ranking evidence; no claim of semantic correctness from score alone
   score=.40*float(d['confidence'])+.33*semantic+.12*unit_near+.08*(len(re.sub(r'\D','',token)) in (5,6,7))+.07*(not trip_near)
   candidates.append({'box':box,'text':txt,'digit_token':token,'ocr_confidence':float(d['confidence']),'orientation':ori,'score':round(score,4),'semantic_anchor':semantic,'unit_near':unit_near,'nearby_labels':[u for _,u in near],'trip_near':trip_near})
 elapsed=time.perf_counter()-started
 # De-duplicate orientation hypotheses mapping to nearly identical source bounds.
 candidates.sort(key=lambda x:x['score'],reverse=True); uniq=[]
 for c in candidates:
  if all(sum(abs(a-b) for a,b in zip(c['box'],z['box']))>28 for z in uniq):uniq.append(c)
 return uniq,all_det,elapsed
rows=[]; times=[]; failed=[]
attempt_log=OUT/'localization_attempts.jsonl'
for typ,names in SETS.items():
 for name in names:
  item=byname[name]
  if item.get('bbox_approved') or item.get('approved'):
   rows.append({'file':name,'status':'skipped_human_approved','bbox_xyxy':item.get('bbox_xyxy')});continue
  # Skip only a prior strong, bounded proposal with matching source hash; retry all uncertain/failed cases.
  prior_path=OUT/'localization_results.jsonl'
  if prior_path.exists():
   prior=[json.loads(line) for line in prior_path.read_text(encoding='utf-8').splitlines() if line.strip() and json.loads(line).get('file')==name]
   if prior:
    z=prior[-1]; image=cv2.imread(str(ROOT/'original_images'/name)); h0,w0=image.shape[:2] if image is not None else (0,0); b=z.get('bbox_xyxy')
    if z.get('status')=='strong' and z.get('sha256')==item['sha256'] and b and 0<=b[0]<b[2]<=w0 and 0<=b[1]<b[3]<=h0:
     rows.append({'file':name,'status':'skipped_prior_valid_success','bbox_xyxy':b});continue
  imgp=ROOT/'original_images'/name; frame=cv2.imread(str(imgp)); t0=time.perf_counter()
  try: candidates,dets,elapsed=detect(frame)
  except Exception as e:
   candidates=[];dets=[];elapsed=time.perf_counter()-t0;reason=f'{type(e).__name__}: {e}'
  else:reason='no_numeric_candidate_with_usable_ocr_box'
  times.append(elapsed);chosen=candidates[0] if candidates else None;runner=candidates[1]['score'] if len(candidates)>1 else 0
  status='failed' if chosen is None else ('strong' if chosen['score']>=.78 and chosen['semantic_anchor'] and chosen['score']-runner>=.07 else 'uncertain')
  if chosen:
   # Save only exact transform-mapped, boundary-validated coordinates. Provisional only.
   b=chosen['box']; hh,ww=frame.shape[:2]
   valid=(0<=b[0]<b[2]<=ww and 0<=b[1]<b[3]<=hh)
   if not valid:chosen=None;status='failed';reason='mapped_coordinates_out_of_bounds'
  if chosen:
   item.update({'bbox_xyxy':chosen['box'],'display_type':typ,'annotation_source':'rapidocr_direct_frame_box','annotation_status':'auto_proposed','bbox_approved':False,'localization_confidence':chosen['score'],'localization_confidence_calibrated':False,'localization_failure_reason':None})
   row={'file':name,'image_id':item['image_id'],'sha256':item['sha256'],'type_provisional':typ,'status':status,'bbox_xyxy':chosen['box'],'score_uncalibrated':chosen['score'],'ocr_text':chosen['text'],'digit_token_hint_not_label':chosen['digit_token'],'orientation':chosen['orientation'],'semantic_anchor':chosen['semantic_anchor'],'all_candidate_count':len(candidates),'candidate_evidence':chosen,'processing_seconds':elapsed,'coordinate_validation':'passed_direct_original_and_inverse_rotations'}
  else:
   row={'file':name,'image_id':item['image_id'],'sha256':item['sha256'],'type_provisional':typ,'status':'failed','bbox_xyxy':None,'reason':reason,'all_candidate_count':0,'processing_seconds':elapsed,'coordinate_validation':'not_applicable'};failed.append(row)
   item.update({'bbox_xyxy':None,'display_type':typ,'annotation_source':'rapidocr_localization_failed','annotation_status':'localization_failed','bbox_approved':False,'localization_confidence':None,'localization_confidence_calibrated':False,'localization_failure_reason':reason})
  # retain image OCR boxes for audit, without treating detected text as a label
  row['ocr_detections']=[{'text':d['text'],'confidence':d['confidence'],'box_original_polygon':d['box'],'orientation':d['orientation']} for d in dets]
  rows.append(row)
  preview=frame.copy(); color=(0,255,0) if status=='strong' else (0,255,255) if chosen else (0,0,255)
  if chosen:
   x1,y1,x2,y2=map(int,chosen['box']);cv2.rectangle(preview,(x1,y1),(x2,y2),color,max(2,round(frame.shape[1]/450)))
  label=f'{name} | {typ} provisional | {status} | score {chosen["score"] if chosen else "n/a"} (uncalibrated)'
  cv2.rectangle(preview,(0,0),(frame.shape[1],38),(0,0,0),-1);cv2.putText(preview,label[:110],(8,26),cv2.FONT_HERSHEY_SIMPLEX,.53,color,2)
  folder='marked_images' if status=='strong' else 'uncertain_images' if status=='uncertain' else 'failed_images';cv2.imwrite(str(OUT/folder/(Path(name).stem+'.jpg')),preview)
  # save every image immediately; reading fields are untouched
  ANNP.write_text(json.dumps(DATA,indent=2,ensure_ascii=False),encoding='utf-8')
  with (OUT/'localization_results.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
  with attempt_log.open('a',encoding='utf-8') as f:f.write(json.dumps({'attempted_at':datetime.now(timezone.utc).isoformat(),'file':name,'status':row['status'],'reason':row.get('reason'),'bbox_xyxy':row.get('bbox_xyxy')},ensure_ascii=False)+'\n')
  print(name,status,chosen['box'] if chosen else reason,flush=True)
# pilot manifest and progress
with (OUT/'bounding_boxes.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=['file','image_id','sha256','type_provisional','status','bbox_xyxy','score_uncalibrated','ocr_text','digit_token_hint_not_label','orientation','processing_seconds','coordinate_validation']);w.writeheader()
 for r in rows:w.writerow({k:(json.dumps(r.get(k)) if k=='bbox_xyxy' and r.get(k) is not None else r.get(k,'')) for k in w.fieldnames})
(OUT/'processing_progress.json').write_text(json.dumps({'run_id':datetime.now(timezone.utc).strftime('pilot10_%Y%m%dT%H%M%SZ'),'processed_images':len(rows),'complete':True,'batch_size':10,'images':[r['file'] for r in rows]},indent=2),encoding='utf-8')
# summarize using per-image actual durations
(Path(OUT/'pilot_results.md')).write_text(f"# 10-image localization pilot\n\n- Processed: {len(rows)}; strong: {sum(r['status']=='strong' for r in rows)}; uncertain: {sum(r['status']=='uncertain' for r in rows)}; failed: {sum(r['status']=='failed' for r in rows)}.\n- Average OCR and localization time: {sum(times)/len(times):.3f}s per image ({len(times)} timed images).\n- Coordinate mapping: direct original frame or exact cv2 quarter-turn inverse homography; boxes checked against source dimensions.\n- Scores are uncalibrated ranking evidence. All proposals provisional and not approved.\n- Candidate token text is retained only as audit evidence and was not written into reading/raw-digit/decimal fields.\n\nReview marked previews before expanding to the 50-image pilot.\n",encoding='utf-8')




