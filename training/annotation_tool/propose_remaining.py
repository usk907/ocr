"""Propose boxes on unannotated images after a detector checkpoint exists. Never approves."""
from pathlib import Path
import argparse,json,hashlib,cv2
ROOT=Path(__file__).resolve().parents[1]; IM=ROOT/'original_images'; ANN=ROOT/'annotations'/'detector_annotations.json'; QUEUE=ROOT/'annotations'/'detector_review_queue.json'
p=argparse.ArgumentParser();p.add_argument('--model',required=True,help='trained .pt or .onnx checkpoint');p.add_argument('--conf',type=float,default=.25);a=p.parse_args()
from ultralytics import YOLO
model=YOLO(a.model);names=model.names; names=[names[i] for i in sorted(names)] if isinstance(names,dict) else list(names); assert names==['mechanical_odometer','digital_odometer'], f'Unexpected model classes: {names}'; data=json.loads(ANN.read_text(encoding='utf-8'));existing={x['file']:x for x in data['items']};GROUPS=json.loads((ROOT/'annotation_tool'/'visual_groups.json').read_text(encoding='utf-8'))['files']; CORR_DATA=json.loads((ROOT/'manifests'/'correlated_visual_groups.json').read_text(encoding='utf-8')); CORR={f:g for g,v in CORR_DATA.get('groups',{}).items() for f in v.get('files',[])};
def dhash(im):
 g=cv2.cvtColor(cv2.resize(im,(9,8)),cv2.COLOR_BGR2GRAY);v=0
 for bit in (g[:,1:]>g[:,:-1]).ravel():v=(v<<1)|int(bit)
 return v
records=[]
for image in sorted(IM.iterdir()):
 if image.suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):continue
 x=existing.get(image.name)
 if x and (x.get('approved_by_human') or x.get('bbox_xyxy') or x.get('annotation_status') in ('approved','rejected','skipped','approved_existing_protected')):continue
 frame=cv2.imread(str(image))
 if frame is None:continue
 h,w=frame.shape[:2];sha=hashlib.sha256(image.read_bytes()).hexdigest()
 if x and x.get('sha256')!=sha:raise ValueError('Hash mismatch '+image.name)
 result=model.predict(str(image),conf=a.conf,verbose=False)[0];boxes=[]
 for b in (result.boxes if result.boxes is not None else []):
  xyxy=[round(float(v),2) for v in b.xyxy[0].tolist()];cls=int(b.cls[0]);conf=float(b.conf[0])
  if cls not in (0,1) or not(0<=xyxy[0]<xyxy[2]<=w and 0<=xyxy[1]<xyxy[3]<=h):continue
  boxes.append({'bbox_xyxy':xyxy,'display_type':'mechanical' if cls==0 else 'digital','score':conf})
 if not x:
  x={'image_id':image.stem,'file':image.name,'sha256':sha,'width':w,'height':h,'bbox_xyxy':None,'display_type':'unknown','type_is_provisional':True,'quota_bucket':'remaining','group_id':GROUPS.get(image.name,{}).get('group_id','sha256_'+sha),'correlation_group_id':CORR.get(image.name),'approved_by_human':False,'annotation_status':'unannotated'};data['items'].append(x);existing[image.name]=x
 if boxes:
  top=max(boxes,key=lambda q:q['score'])
  x['suggested_bbox_xyxy']=top['bbox_xyxy'];x['bbox_xyxy']=top['bbox_xyxy']
  if not x.get('type_selected_by_human'):x['display_type']=top['display_type']
  x['type_is_provisional']=not bool(x.get('type_selected_by_human'));x['proposal_source']=str(a.model);x['proposal_confidence']=top['score'];x['proposal_confidence_calibrated']=False;x['approved_by_human']=False;x['annotation_status']='suggestion_pending_review';x['annotation_source']='model_proposal';x['all_model_proposals']=boxes;records.append({'file':image.name,'sha256':sha,'proposals':boxes,'approved_by_human':False})
# Add every model suggestion to the same human review queue. Suggestions remain provisional.
if QUEUE.exists():
 queue=json.loads(QUEUE.read_text(encoding='utf-8'))
else:
 queue={'schema_version':1,'classes':data.get('classes',{'0':'mechanical_odometer','1':'digital_odometer'}),'queue_name':'Model-assisted proposal review','source':'trained_detector','items':[]}
queued={(x.get('file'),x.get('sha256')) for x in queue.get('items',[])}
for r in records:
 x=existing[r['file']]
 key=(x['file'],x['sha256'])
 if key in queued:continue
 q=dict(x);q.update({'ai_proposal_bbox_xyxy':x.get('suggested_bbox_xyxy'),'ai_proposal_display_type':x.get('display_type'),'ai_proposal_source':'trained_detector','ai_proposal_semantic_status':'model_generated_requires_human_review','approved_by_human':False,'annotation_status':'suggestion_pending_review','type_is_provisional':not bool(x.get('type_selected_by_human'))})
 queue['items'].append(q);queued.add(key)
ANN.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
tmp=QUEUE.with_suffix('.json.tmp');tmp.write_text(json.dumps(queue,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');tmp.replace(QUEUE)
with (ROOT/'localization_results_v2'/'model_proposals.jsonl').open('a',encoding='utf-8') as f:
 for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
print(f'Added {len(records)} unapproved model suggestions to the human review queue. No proposal was approved.')

