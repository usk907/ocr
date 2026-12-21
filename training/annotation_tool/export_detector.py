"""Export only human-approved detector boxes with duplicate/correlation-safe splits."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import csv, hashlib, json, random, shutil, tempfile
import cv2
ROOT=Path(__file__).resolve().parents[1]; ANN=ROOT/'annotations'/'detector_annotations.json'; SRC=ROOT/'original_images'; OUT=ROOT/'detector_dataset'
CLASSES={'mechanical':0,'digital':1}; RATIOS={'train':.70,'val':.15,'test':.15}
def write_json(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def assign_splits(records):
 grouped=defaultdict(list)
 for x in records:grouped[x.get('correlation_group_id') or x.get('group_id') or ('sha256_'+x['sha256'])].append(x)
 result={};by_class=defaultdict(list);mixed=[]
 for g,rows in grouped.items():
  cs={r['display_type'] for r in rows}
  if len(cs)==1:by_class[next(iter(cs))].append((g,rows))
  else:mixed.append((g,rows))
 for cls,gs in by_class.items():
  random.Random(7319+CLASSES[cls]).shuffle(gs);gs.sort(key=lambda z:-len(z[1]));total=sum(len(r) for _,r in gs);target={s:RATIOS[s]*total for s in RATIOS};actual={s:0 for s in RATIOS}
  for g,rows in gs:
   s=max(RATIOS,key=lambda k:(target[k]-actual[k],RATIOS[k]*len(records)-sum(len(v) for gg,v in grouped.items() if result.get(gg)==k)))
   result[g]=s;actual[s]+=len(rows)
 for g,rows in mixed:result[g]=max(RATIOS,key=lambda k:RATIOS[k]*len(records)-sum(len(v) for gg,v in grouped.items() if result.get(gg)==k))
 return result,grouped
def main():
 data=json.loads(ANN.read_text(encoding='utf-8'));approved=[x for x in data['items'] if x.get('approved_by_human')]
 for x in approved:
  if x.get('annotation_status') not in ('approved','approved_existing_protected'):raise ValueError('approved flag/status disagreement: '+x['file'])
  if x.get('display_type') not in CLASSES or not x.get('bbox_xyxy'):raise ValueError('approved item missing class/box: '+x['file'])
  image=SRC/x['file']
  if not image.is_file():raise FileNotFoundError(image)
  if hashlib.sha256(image.read_bytes()).hexdigest()!=x.get('sha256'):raise ValueError('SHA-256 mismatch: '+x['file'])
  frame=cv2.imread(str(image))
  if frame is None:raise ValueError('cannot decode '+x['file'])
  h,w=frame.shape[:2]
  if x.get('width') and (x['width']!=w or x['height']!=h):raise ValueError('dimension mismatch: '+x['file'])
  b=list(map(float,x['bbox_xyxy']))
  if len(b)!=4 or not(0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h):raise ValueError('out-of-bounds box: '+x['file'])
  x['_width'],x['_height']=w,h
 bysha={};deduped=[];excluded=[]
 for x in approved:
  sha=x['sha256']
  if sha not in bysha:bysha[sha]=x;deduped.append(x);continue
  prev=bysha[sha]
  if prev['display_type']!=x['display_type'] or prev['bbox_xyxy']!=x['bbox_xyxy']:raise ValueError('conflicting labels for identical bytes: '+prev['file']+' / '+x['file'])
  excluded.append({'file':x['file'],'sha256':sha,'deduplicated_into':prev['file'],'reason':'identical image bytes'})
 if not deduped:raise SystemExit('No human-approved detector boxes are available yet.')
 split_by_group,groups=assign_splits(deduped);seen={}
 for g,s in split_by_group.items():
  if g in seen and seen[g]!=s:raise AssertionError('group leakage '+g)
  seen[g]=s
 stage=Path(tempfile.mkdtemp(prefix='odometer_detector_export_'));manifest=[]
 for s in RATIOS:(stage/'images'/s).mkdir(parents=True,exist_ok=True);(stage/'labels'/s).mkdir(parents=True,exist_ok=True)
 for x in deduped:
  g=x.get('correlation_group_id') or x.get('group_id') or ('sha256_'+x['sha256']);s=split_by_group[g];image=SRC/x['file'];w,h=x['_width'],x['_height'];b=list(map(float,x['bbox_xyxy']));cls=CLASSES[x['display_type']]
  shutil.copy2(image,stage/'images'/s/image.name);(stage/'labels'/s/(image.stem+'.txt')).write_text(f"{cls} {(b[0]+b[2])/(2*w):.8f} {(b[1]+b[3])/(2*h):.8f} {(b[2]-b[0])/w:.8f} {(b[3]-b[1])/h:.8f}\n",encoding='ascii')
  manifest.append({'file':image.name,'sha256':x['sha256'],'group_id':x.get('group_id'),'correlation_group_id':x.get('correlation_group_id') or '', 'split_group':g,'split':s,'class_id':cls,'class_name':x['display_type'],'width':w,'height':h,'bbox_xyxy':json.dumps(b),'annotation_source':x.get('annotation_source'),'approved_by_human':True})
 (stage/'data.yaml').write_text('path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: mechanical_odometer\n  1: digital_odometer\n',encoding='utf-8')
 with (stage/'export_manifest.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
 counts={s:Counter(r['class_name'] for r in manifest if r['split']==s) for s in RATIOS}
 write_json(stage/'group_assignments.json',{'ratios':RATIOS,'group_to_split':split_by_group,'group_count':len(groups),'method':'class-stratified group allocation; exact and correlated groups indivisible'})
 write_json(stage/'provenance.json',{'generated_at':datetime.now().astimezone().isoformat(timespec='seconds'),'source_annotation_file':'annotations/detector_annotations.json','exported_human_approved_unique_images':len(deduped),'excluded_duplicate_aliases':excluded,'classes':{str(v):k+'_odometer' for k,v in CLASSES.items()},'split_class_counts':{s:dict(c) for s,c in counts.items()}})
 for s in RATIOS:
  ims=list((stage/'images'/s).iterdir());labs=list((stage/'labels'/s).iterdir())
  if len(ims)!=len(labs):raise AssertionError('image/label count mismatch '+s)
  for im in ims:
   lab=stage/'labels'/s/(im.stem+'.txt');parts=lab.read_text().split()
   if len(parts)!=5 or int(parts[0]) not in(0,1) or any(not 0<=float(v)<=1 for v in parts[1:]):raise AssertionError('invalid YOLO label '+str(lab))
 if len(groups)>=3 and {r['split'] for r in manifest}!=set(RATIOS):raise AssertionError('all splits need groups')
 OUT.mkdir(parents=True,exist_ok=True)
 for name in ('images','labels','data.yaml','export_manifest.csv','group_assignments.json','provenance.json'):
  dest=OUT/name;src=stage/name
  if dest.is_dir():shutil.rmtree(dest)
  elif dest.exists():dest.unlink()
  shutil.move(str(src),str(dest))
 shutil.rmtree(stage,ignore_errors=True)
 print(json.dumps({'approved_source_records':len(approved),'exported_unique_images':len(deduped),'deduplicated_aliases':len(excluded),'groups':len(groups),'split_images':{s:sum(r['split']==s for r in manifest) for s in RATIOS},'class_counts':{s:dict(counts[s]) for s in RATIOS},'total_class_counts':dict(Counter(x['display_type'] for x in deduped)),'human_approved_only':True,'leakage_check':'PASS'},indent=2))
if __name__=='__main__':main()
