from pathlib import Path
import json,csv,cv2,collections
ROOT=Path.cwd();T=ROOT/'training';IM=T/'original_images';OUT=T/'annotation_tool';BASE=ROOT/'benchmarks/visual_connectivity_fix_v1/phase_7a_3b'
ann=json.loads((T/'annotations/annotations.json').read_text(encoding='utf-8'))['items'];byname={x['file']:x for x in ann};target={}
existing_ann=T/'annotations'/'detector_annotations.json'
if existing_ann.exists():
 old=json.loads(existing_ann.read_text(encoding='utf-8'))['items']
 if any(x.get('approved_by_human') or x.get('type_selected_by_human') for x in old):raise SystemExit('Existing human work found; refusing to regenerate/overwrite the annotation queue.')
with (BASE/'targeted_dataset.csv').open(encoding='utf-8-sig',newline='') as f:
 for r in csv.DictReader(f):
  if r['family'] in ('mechanical','digital'):target[Path(r['path'].replace('\\','/')).name]=r['family']
other=collections.defaultdict(set)
for fn,typ in [('mechanical_recognition_results.csv','mechanical'),('digital_recognition_results.csv','digital'),('manual_digital_recognition_results.csv','digital')]:
 with (BASE/fn).open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   n=Path(r.get('path','').replace('\\','/')).name
   if n in byname:other[n].add(typ)
pilot={}
for line in (T/'localization_results_v2/localization_results.jsonl').read_text(encoding='utf-8').splitlines():
 r=json.loads(line)
 if r.get('sha256') and r.get('bbox_xyxy'):pilot[r['file']]=r
rows=[]
for p in IM.iterdir():
 if not p.is_file() or p.name not in byname:continue
 im=cv2.imread(str(p))
 if im is None:continue
 h,w=im.shape[:2];g=cv2.cvtColor(cv2.resize(im,(9,8)),cv2.COLOR_BGR2GRAY);bits=(g[:,1:]>g[:,:-1]).ravel();dh=0
 for b in bits:dh=(dh<<1)|int(b)
 gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);sharp=float(cv2.Laplacian(gray,cv2.CV_64F).var());bright=float(gray.mean());typ=target.get(p.name)
 if typ is None and len(other[p.name])==1:typ=next(iter(other[p.name]))
 rows.append({'file':p.name,'sha':byname[p.name]['sha256'],'w':w,'h':h,'dh':dh,'sharp':sharp,'bright':bright,'type':typ or 'unknown','pilot':pilot.get(p.name)})
groups=[]
for r in rows:
 group=next((g for g in groups if any((r['dh']^x['dh']).bit_count()<=3 for x in g)),None)
 if group is None:groups.append([r])
 else:group.append(r)
for i,g in enumerate(groups):
 for r in g:r['group']=f'visgrp_{i+1:04d}'
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'visual_groups.json').write_text(json.dumps({'method':'64-bit dHash Hamming distance <=3; proxy only','files':{r['file']:{'sha256':r['sha'],'group_id':r['group']} for r in rows},'groups':len(groups),'multi_image_groups':sum(len(g)>1 for g in groups)},indent=2),encoding='utf-8')
for r in rows:r['quality']=.55*min(1,r['sharp']/250)+.30*min(1,min(r['w'],r['h'])/900)+.15*max(0,1-abs(r['bright']-115)/150)
chosen=[];used=set()
def push(r,bucket):
 if r['group'] in used:return False
 r['bucket']=bucket;chosen.append(r);used.add(r['group']);return True
pilot_names={'mechanical':['od1.jpg','od32.jpg','ODO V 1.jpg','ODO V 14.jpg','odo_0056.jpg'],'digital':['od15.jpg','ODO V 10.jpg','ODO V 17.jpg','ODO V 6.jpg','ODO VIK 040.jpg']}
for typ in ['mechanical','digital']:
 bucket=typ+'_review'
 for n in pilot_names[typ]:
  r=next((x for x in rows if x['file']==n),None)
  if r:push(r,bucket)
 for r in sorted((x for x in rows if x['type']==typ),key=lambda x:(x['quality'],x['file']),reverse=True):
  if sum(x['bucket']==bucket for x in chosen)>=50:break
  push(r,bucket)
 for r in sorted((x for x in rows if x['type']=='unknown'),key=lambda x:(x['quality'],x['file']),reverse=True):
  if sum(x['bucket']==bucket for x in chosen)>=50:break
  push(r,bucket)
items=[]
for i,r in enumerate(chosen,1):
 original=byname[r['file']];q=r['pilot'];box=q.get('bbox_xyxy') if q else None
 items.append({'image_id':original['image_id'],'file':r['file'],'sha256':r['sha'],'width':r['w'],'height':r['h'],'bbox_xyxy':box,'suggested_bbox_xyxy':box,'display_type':r['type'],'type_is_provisional':True,'type_hint_source':'targeted_dataset/benchmark; unverified' if r['type']!='unknown' else 'unknown; choose during review','quota_bucket':r['bucket'],'group_id':r['group'],'approved_by_human':False,'type_selected_by_human':False,'annotation_status':'suggestion_pending_review' if box else 'unannotated','proposal_source':'prior_10_image_pilot' if box else None,'proposal_confidence':q.get('score_uncalibrated') if q else None,'proposal_confidence_calibrated':False,'order':i})
OUT.mkdir(exist_ok=True)
(T/'annotations'/'detector_annotations.json').write_text(json.dumps({'schema_version':1,'classes':{'0':'mechanical_odometer','1':'digital_odometer'},'items':items},indent=2,ensure_ascii=False),encoding='utf-8')
with (OUT/'detector_selection.csv').open('w',newline='',encoding='utf-8') as f:
 fields=['order','file','sha256','quota_bucket','suggested_type','type_hint_source','width','height','group_id','pilot_suggestion'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for x in items:w.writerow({k:x.get(k,'') for k in fields})
s={'available_images':len(rows),'selected':len(items),'review_buckets':dict(collections.Counter(x['quota_bucket'] for x in items)),'provisional_type_hints':dict(collections.Counter(x['display_type'] for x in items)),'pilot_suggestions_imported_by_SHA256':sum(x['suggested_bbox_xyxy'] is not None for x in items),'near_duplicate_groups_total':len(groups),'near_duplicate_groups_with_multiple_images':sum(len(g)>1 for g in groups),'note':'Quota buckets are balanced; type hints remain provisional and 50%+ may need human classification. Near-duplicate dHash groups are a leakage proxy; vehicle/session identifiers were not available.'}
(OUT/'selection_summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8');print(json.dumps(s,indent=2))

