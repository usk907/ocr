"""Resumable conservative localization from saved artifacts; refuses unknown coordinate spaces."""
from pathlib import Path
import json, hashlib, time, csv, sys
import cv2
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'localization_results'; ANN=ROOT/'annotations'/'annotations.json'; BATCH=int(sys.argv[1]) if len(sys.argv)>1 else 50
DATA=json.loads(ANN.read_text(encoding='utf-8')); PROGRESS=OUT/'processing_progress.json'
progress=json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {'completed_hashes':{},'batches':[]}
# Saved debug localized windows lack an original-image inverse transform. Do not infer boxes from them.
# Runtime OCR is unavailable unless RapidOCR is provided in this independent environment.
try:
 from rapidocr import RapidOCR
 _engine=RapidOCR()
except Exception as exc:
 _engine=None; rapid_error=f'RapidOCR unavailable: {type(exc).__name__}: {exc}'
else: rapid_error=''
def result(item):
 path=ROOT/'original_images'/item['file']; digest=hashlib.sha256(path.read_bytes()).hexdigest()
 if digest != item.get('sha256'): return {'status':'failed','reason':'sha256_mismatch'}
 frame=cv2.imread(str(path))
 if frame is None:return {'status':'failed','reason':'image_decode_failed'}
 h,w=frame.shape[:2]
 # Do not write speculative proposals. Only mapped source coordinates would pass validation.
 saved=item.get('ocr_hints',[])
 reason=rapid_error or 'no_saved_localization_with_valid_original_coordinate_transform'
 # current artifacts are crop-local and do not store the image-to-source inverse matrix
 valid=[]
 for hint in saved:
  if hint.get('coordinate_space')=='original' and hint.get('bbox_xyxy'):
   b=list(map(float,hint['bbox_xyxy']))
   if len(b)==4 and 0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h:valid.append((b,hint))
 if valid:
  b,src=valid[0]; status='uncertain'; reason='saved_original_coordinate_proposal_unreviewed'; item.update({'bbox_xyxy':b,'display_type':src.get('display_type','unknown'),'annotation_source':'saved_localization_original_coordinates','annotation_status':'auto_proposed','localization_confidence':src.get('confidence'),'localization_confidence_calibrated':False,'localization_failure_reason':None})
 else:
  status='failed'; b=None; item.update({'bbox_xyxy':None,'display_type':item.get('display_type') if item.get('display_type')!='unknown' else 'unknown','annotation_source':'automatic_localization_failed','annotation_status':'localization_failed','localization_confidence':None,'localization_confidence_calibrated':False,'localization_failure_reason':reason})
 target=OUT/('marked_images' if status=='strong' else 'uncertain_images' if status=='uncertain' else 'failed_images')/(Path(item['file']).stem+'.jpg')
 preview=frame.copy()
 if b:
  x1,y1,x2,y2=map(int,b);cv2.rectangle(preview,(x1,y1),(x2,y2),(0,255,0) if status=='strong' else (0,255,255),max(2,w//500)); color=(0,255,0) if status=='strong' else (0,255,255); label=f"{item.get('display_type','unknown')} | score uncalibrated"
 else:
  color=(0,0,255);label='UNKNOWN | LOCALIZATION FAILED'
 cv2.rectangle(preview,(0,0),(min(w,800),70),(0,0,0),-1);cv2.putText(preview,item['file'],(10,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2);cv2.putText(preview,label,(10,55),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2);cv2.imwrite(str(target),preview)
 return {'image_id':item['image_id'],'file':item['file'],'sha256':digest,'width':w,'height':h,'bbox_xyxy':b,'display_type':item.get('display_type','unknown'),'status':status,'evidence_score':None,'evidence_score_note':'uncalibrated; unavailable' if b else None,'reason':reason,'source':'saved artifacts checked; no OCR rerun' if saved else 'automatic pipeline unavailable'}
# Run in batches and persist state immediately after each batch.
items=[x for x in DATA['items'] if (ROOT/'original_images'/x['file']).is_file()]; byhash={}
for i,x in enumerate(items):byhash.setdefault(x['sha256'],[]).append(i)
unique=[inds[0] for inds in byhash.values() if items[inds[0]]['sha256'] not in progress['completed_hashes']]
allrows=[]; t0=time.perf_counter(); processed=0
for start in range(0,len(unique),BATCH):
 indexes=unique[start:start+BATCH]; batchrows=[]
 for ix in indexes:
  x=items[ix]; key=x['sha256']; row=result(x); batchrows.append(row); progress['completed_hashes'][key]=row; processed+=1
  for dupe_ix in byhash[key][1:]:
   d=items[dupe_ix]; d.update({k:x.get(k) for k in ['bbox_xyxy','display_type','annotation_source','annotation_status','localization_confidence','localization_confidence_calibrated','localization_failure_reason']}); progress['completed_hashes'][key]['duplicate_files']=[items[j]['file'] for j in byhash[key]]
  # append result log for current unique image
 with (OUT/'localization_results.jsonl').open('a',encoding='utf-8') as f:
  for r in batchrows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 ANN.write_text(json.dumps(DATA,indent=2,ensure_ascii=False),encoding='utf-8')
 progress['batches'].append({'offset':start,'count':len(indexes),'last_file':items[indexes[-1]]['file'] if indexes else None,'completed_at':time.strftime('%Y-%m-%dT%H:%M:%S')});PROGRESS.write_text(json.dumps(progress,indent=2),encoding='utf-8')
 print(f"completed {min(start+len(indexes),len(unique))}/{len(unique)} unique",flush=True)
# Aggregate latest progress rows and duplicate aliases.
rows=[]
for ix,x in enumerate(items):
 r=progress['completed_hashes'].get(x['sha256'])
 if r:rows.append({**r,'file':x['file'],'image_id':x['image_id']})
with (OUT/'bounding_boxes.csv').open('w',newline='',encoding='utf-8') as f:
 fields=['file','image_id','sha256','width','height','bbox_xyxy','display_type','status','reason'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();
 for r in rows:w.writerow({**r,'bbox_xyxy':json.dumps(r['bbox_xyxy'])})
with (OUT/'failed_localization.csv').open('w',newline='',encoding='utf-8') as f:
 fields=['file','sha256','reason'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();
 for r in rows:
  if r['status']=='failed':w.writerow({'file':r['file'],'sha256':r['sha256'],'reason':r['reason']})
from collections import Counter
c=Counter(r['status'] for r in rows);elapsed=time.perf_counter()-t0
(OUT/'localization_summary.md').write_text(f"# Localization summary\n\nImages: {len(items)}; unique SHA-256 processed: {len(progress['completed_hashes'])}; mechanical localized: 0; digital localized: 0; strong: {c['strong']}; uncertain: {c['uncertain']}; failed: {c['failed']}. Manual review required: {len(items)}. Runtime this invocation: {elapsed:.2f}s; average per newly processed unique image: {elapsed/max(processed,1):.3f}s.\n\nSaved diagnostic crops did not include validated transforms back to the original frame. {rapid_error or 'RapidOCR was not initialized.'} No coordinates were invented. All failed records retain original text fields and remain unapproved.\n",encoding='utf-8')



