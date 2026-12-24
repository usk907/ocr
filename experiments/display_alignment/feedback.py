"""Explicit human feedback cycles. Candidate models never approve their own labels."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from analysis.detector import DisplayDetector


def now():return datetime.now(timezone.utc).isoformat()
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2)


def initialize(db,config):
    db.executescript('''CREATE TABLE IF NOT EXISTS feedback_models(version TEXT PRIMARY KEY,data TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS feedback_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS candidate_versions(version TEXT,image TEXT,data TEXT NOT NULL,PRIMARY KEY(version,image));
      CREATE TABLE IF NOT EXISTS feedback_events(id INTEGER PRIMARY KEY,at TEXT,action TEXT,data TEXT);''')
    initial={'version':'initial','checkpoint':config.get('model'),'sha256':config.get('model_sha256'),
             'metrics':None,'promoted':True,'parent':None}
    with db:
        db.execute('INSERT OR IGNORE INTO feedback_models VALUES (?,?)',('initial',json.dumps(initial)))
        db.execute("INSERT OR IGNORE INTO feedback_meta VALUES ('active','initial')")


def event(db,action,data):db.execute('INSERT INTO feedback_events(at,action,data) VALUES (?,?,?)',(now(),action,json.dumps(data)))
def active(db):
    row=db.execute("SELECT value FROM feedback_meta WHERE key='active'").fetchone()
    return json.loads(db.execute('SELECT data FROM feedback_models WHERE version=?',(row[0],)).fetchone()[0]) if row else {'version':'initial','metrics':None}


def candidate_row(db,row):
    original=dict(row);original['prediction_version']='initial'
    w,h=row.get('inference_dimensions',[1,1])
    original['review_flags']=flags(row['detections'],row['detections'],w,h)
    if db.execute('SELECT 1 FROM decisions WHERE image=?',(row['image'],)).fetchone():return original
    model=active(db);original['prediction_version']=model['version'];original['checkpoint_sha256']=model.get('sha256')
    candidate=db.execute('SELECT data FROM candidate_versions WHERE version=? AND image=?',(model['version'],row['image'])).fetchone()
    if candidate:
        data=json.loads(candidate[0]);original.update(detections=data['detections'],status='feedback_candidate',review_flags=data['flags'])
    else:
        initial=json.loads(db.execute("SELECT data FROM feedback_models WHERE version='initial'").fetchone()[0])
        original.update(prediction_version='initial',checkpoint_sha256=initial.get('sha256'))
    return original


def gold(db):
    return {name:json.loads(data) for name,data in db.execute('SELECT image,data FROM decisions')
            if json.loads(data).get('reviewer_approved') is True and json.loads(data).get('boundary_confirmed') is True
            and json.loads(data).get('status') in ('approved','corrected')}


def gold_signature(d):
    return hashlib.sha256(json.dumps([d['source_sha256'],d['final_box']],sort_keys=True).encode()).hexdigest()


def hardware():
    import torch
    info={'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),'device':'cpu','batch':1}
    try:info['nvidia_smi']=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free','--format=csv,noheader'],capture_output=True,text=True,timeout=10).stdout.strip()
    except (OSError,subprocess.TimeoutExpired):info['nvidia_smi']='unavailable'
    if torch.cuda.is_available():
        free,total=torch.cuda.mem_get_info();info.update(device=0,free_bytes=free,total_bytes=total,batch=1 if free<3*2**30 else 2 if free<6*2**30 else 4)
    return info


def iou(a,b):
    if a is None or b is None:return 0.
    x,y=max(a[0],b[0]),max(a[1],b[1]);r,t=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,r-x)*max(0,t-y)
    return inter/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def quality(items):
    n=len(items)
    if not n:raise ValueError('Empty holdout cannot establish quality')
    hits=sum(i['iou']>=.5 for i in items);predicted=sum(i['predictions'] for i in items)
    return {'mean_iou':sum(i['iou'] for i in items)/n,'recall_iou50':hits/n,
            'precision_iou50':hits/predicted if predicted else 0.,'oversize_rate':sum(i['oversize'] for i in items)/n,
            'images':n,'items':items}


def passes(baseline,new,min_gain=.01,max_drop=.02):
    if baseline['images']!=new['images'] or not baseline['images']:return False
    old={r['image']:r for r in baseline['items']};fresh={r['image']:r for r in new['items']}
    return (set(old)==set(fresh) and new['mean_iou']>=baseline['mean_iou']+min_gain and
        new['recall_iou50']>=baseline['recall_iou50'] and new['precision_iou50']>=baseline['precision_iou50'] and
        new['oversize_rate']<=baseline['oversize_rate'] and
        all(fresh[k]['iou']>=old[k]['iou']-max_drop and fresh[k]['oversize']<=old[k]['oversize'] for k in old))


def flags(detections,previous,w,h,conf=.35,area=.25,disagreement=.5):
    reasons=[]
    if not detections:reasons.append('no_detection')
    if len(detections)>1:reasons.append('multiple_detections')
    if detections and detections[0]['score']<conf:reasons.append('low_confidence')
    if any((d['xyxy'][2]-d['xyxy'][0])*(d['xyxy'][3]-d['xyxy'][1])/(w*h)>area for d in detections):reasons.append('large_box_possible_gauge')
    if bool(detections)!=bool(previous) or (detections and previous and iou(detections[0]['xyxy'],previous[0]['xyxy'])<disagreement):reasons.append('model_disagreement')
    return reasons


def groups(store):
    """Conservative duplicate grouping across the WHOLE pool, before split assignment."""
    rows=store.rows;parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):parent[find(i)]=find(j)
    signatures=[];hashes={};declared={}
    # Include project correlation/vehicle grouping where supplied in existing manifests.
    for path in (ROOT/'training/annotations/detector_annotations.json',ROOT/'training/manifests/correlated_visual_groups.json'):
        if not path.exists():continue
        data=json.loads(path.read_text())
        for row in data.get('items',[]):
            for field in ('group_id','correlation_group_id','vehicle_group','dashboard_group'):
                if row.get(field):declared.setdefault(Path(row['file']).name,[]).append(field+':'+row[field])
        for key,value in data.get('groups',{}).items():
            for filename in value.get('files',[]):declared.setdefault(Path(filename).name,[]).append('correlated:'+key)
    known={}
    for i,row in enumerate(rows):
        image=np.asarray(store.load_image(row))
        variants=[]
        for turns in range(4):
            gray=cv2.cvtColor(cv2.resize(np.rot90(image,turns),(9,8)),cv2.COLOR_RGB2GRAY)
            variants.append(int(''.join('1' if b else '0' for b in (gray[:,1:]>gray[:,:-1]).ravel()),2))
        for j,sigs in enumerate(signatures):
            if min((a^b).bit_count() for a in variants for b in sigs)<=4:union(i,j)
        signatures.append(variants)
        if row['sha256'] in hashes:union(i,hashes[row['sha256']])
        hashes[row['sha256']]=i
        for key in declared.get(Path(row['image']).name,[]):
            if key in known:union(i,known[key])
            known[key]=i
    components={}
    for i,row in enumerate(rows):components.setdefault(find(i),[]).append(row['image'])
    assignments={};components_out=[]
    for names in components.values():
        key=min(store.byname[name]['sha256'] for name in names)
        bucket=int(key[:8],16)%100;part='train' if bucket<60 else 'val' if bucket<80 else 'holdout'
        for name in names:assignments[name]=part
        components_out.append({'group':key,'images':names,'split':part})
    return {'assignments':assignments,'groups':components_out,'human_group_reviewed':False,
            'method':'exact SHA, rotation-normalized dHash <=4, declared groups; semantic grouping needs human review'}


def freeze_holdout(store,folder,split,approved):
    path=folder/'fixed_holdout.json'
    if path.exists():
        fixed=json.loads(path.read_text())
        for name,d in fixed.items():
            if name not in approved or approved[name]['final_box']!=d['final_box'] or approved[name]['source_sha256']!=d['source_sha256']:
                raise ValueError('Frozen holdout label changed/retracted; start a separately reviewed experiment, never silently replace holdout')
        return fixed
    fixed={name:d for name,d in approved.items() if split['assignments'][name]=='holdout'}
    write(path,fixed);return fixed


def ensure_model(path):
    import ast,onnx
    metadata={x.key:x.value for x in onnx.load(str(path)).metadata_props}
    if ast.literal_eval(metadata.get('names','{}'))!={0:'odometer_display'}:raise ValueError('Wrong checkpoint class mapping')
    return DisplayDetector(path,threshold=.1,input_size=640,nms_threshold=.45,limit=100)


def detect(model,image):
    frame=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)
    result=model.detect(frame)
    for d in result:
        x,y,w,h=d['box'];d.update(xyxy=[x,y,x+w,y+h],class_name='odometer_display')
    return result


def evaluate(store,checkpoint,fixed):
    model=ensure_model(checkpoint);items=[]
    for name,label in fixed.items():
        ds=[d for d in detect(model,store.load_image(store.byname[name])) if d['score']>=.35]
        predicted=ds[0]['xyxy'] if ds else None;truth=label['final_box']
        ratio=((predicted[2]-predicted[0])*(predicted[3]-predicted[1])/((truth[2]-truth[0])*(truth[3]-truth[1]))) if predicted else 0
        items.append({'image':name,'iou':iou(predicted,truth),'predictions':len(ds),'oversize':int(ratio>2),
                      'predicted_box':predicted,'truth':truth})
    return quality(items)


def regenerate(store,model,folder,area):
    if digest(model['checkpoint'])!=model['sha256']:raise ValueError('Checkpoint hash mismatch')
    detector=ensure_model(model['checkpoint']);previous=active(store.db);records=[]
    for row in store.rows:
        if store.db.execute('SELECT 1 FROM decisions WHERE image=?',(row['image'],)).fetchone():continue
        prev=candidate_row(store.db,row);image=store.load_image(row);w,h=image.size
        ds=detect(detector,image)
        record={'image':row['image'],'source_sha256':row['sha256'],'version':model['version'],
                'checkpoint_sha256':model['sha256'],'created_at':now(),'detections':ds,
                'previous_version':prev['prediction_version'],'previous_predictions':prev['detections'],
                'flags':flags(ds,prev['detections'],w,h,area=area),'reviewer_approved':False}
        records.append(record)
    write(folder/'candidate_comparison.json',records)
    return records


def activate(store,model,records,action,expected):
    # Single transaction: never expose a half-published candidate version.
    with store.db:
        store.db.execute('BEGIN IMMEDIATE')
        if active(store.db)['version']!=expected:raise ValueError('Active model changed during cycle')
        if action=='promote':
            current=gold(store.db)
            if any(name not in current or gold_signature(current[name])!=signature for name,signature in model.get('required_gold',{}).items()):
                raise ValueError('Reviewed gold changed during training/evaluation; promotion canceled')
        store.db.execute('INSERT OR REPLACE INTO feedback_models VALUES (?,?)',(model['version'],json.dumps(model)))
        for r in records:
            if store.db.execute('SELECT 1 FROM decisions WHERE image=?',(r['image'],)).fetchone():continue
            store.db.execute('INSERT OR REPLACE INTO candidate_versions VALUES (?,?,?)',(model['version'],r['image'],json.dumps(r)))
        store.db.execute("UPDATE feedback_meta SET value=? WHERE key='active'",(model['version'],))
        event(store.db,action,{'from':expected,'to':model['version'],'candidate_count':len(records),'model':model})


def cycle(store,args):
    approved=gold(store.db);folder=store.folder/'feedback';split_path=folder/'split_groups.json'
    model=active(store.db);device=hardware()
    if args.trainable is None and model.get('trainable'):args.trainable=Path(model['trainable'])
    used=set(model.get('trained_examples',[]));fresh=set(approved)-used
    split=json.loads(split_path.read_text()) if split_path.exists() else None
    blockers=[]
    if len(approved)<args.min_approved:blockers.append(f'Need {args.min_approved} approved examples; have {len(approved)}')
    if len(fresh)<args.batch_new:blockers.append(f'Need {args.batch_new} newly approved examples; have {len(fresh)}')
    if not split or not split.get('human_group_reviewed'):blockers.append('Duplicate/related-image split groups need explicit review')
    if not args.trainable or not args.trainable.is_file() or args.trainable.suffix!='.pt':blockers.append('A local trainable detector .pt is required; ONNX cannot be fine-tuned; downloads disabled')
    if split:
        if hasattr(store,'byname') and set(split['assignments'])!=set(store.byname):
            blockers.append('Split inventory differs from image inventory')
        approval=store.db.execute("SELECT data FROM feedback_events WHERE action='groups_approved' ORDER BY id DESC LIMIT 1").fetchone()
        if not approval or json.loads(approval[0]).get('sha256')!=digest(split_path):blockers.append('Grouping changed since approval')
        counts={part:sum(split['assignments'][n]==part for n in approved) for part in ('train','val','holdout')}
        for part,minimum in [('train',args.min_train),('val',args.min_val),('holdout',args.min_holdout)]:
            if counts[part]<minimum:blockers.append(f'Need {minimum} approved {part} examples; have {counts[part]}')
    else:counts=None
    result={'approved_examples':len(approved),'newly_approved':len(fresh),'split_counts':counts,'hardware':device,
            'active_version':model['version'],'blockers':blockers,'training_started':False,'dry_run':args.dry_run}
    if args.dry_run:print(json.dumps(result,indent=2));return
    version=datetime.now(timezone.utc).strftime('v%Y%m%dT%H%M%S%fZ')
    out=folder/'cycles'/version;out.mkdir(parents=True,exist_ok=False)
    write(out/'plan.json',result)
    if blockers:print(json.dumps(result,indent=2));return
    # Every run captures the exact reviewed gold and model hash; never use exported candidates.
    fixed=freeze_holdout(store,folder,split,approved)
    if len(fixed)<args.min_holdout:raise ValueError('Frozen holdout too small; cannot promote safely')
    train_names=[n for n in approved if split['assignments'][n]=='train']
    val_names=[n for n in approved if split['assignments'][n]=='val']
    fresh_training=set(train_names)-set(model.get('trained_examples',[]))
    if len(fresh_training)<args.batch_new:raise ValueError('Not enough new training examples after holdout exclusion')
    os.environ['YOLO_OFFLINE']='true'
    os.environ['YOLO_AUTOINSTALL']='false'
    if digest(model['checkpoint'])!=model['sha256']:raise ValueError('Active checkpoint changed')
    from ultralytics import YOLO
    from ultralytics.utils import checks,downloads
    # Fail closed if any optional asset/dependency is missing; never fetch it.
    def deny_download(*a,**kw):raise RuntimeError('Downloads disabled for feedback training; supply dependencies/assets locally')
    downloads.safe_download=deny_download
    checks.AUTOINSTALL=False
    pt=YOLO(str(args.trainable.resolve()))
    if pt.names!={0:'odometer_display'}:raise ValueError('Trainable .pt must have class 0 = odometer_display')
    for part,names in [('train',train_names),('val',val_names)]:
        for n in names:
            d=approved[n];image=store.load_image(store.byname[n]);w,h=image.size
            im=out/'dataset/images'/part/Path(n).with_suffix('.png');im.parent.mkdir(parents=True,exist_ok=True);image.save(im)
            x,y,x2,y2=d['final_box'];lab=out/'dataset/labels'/part/Path(n).with_suffix('.txt');lab.parent.mkdir(parents=True,exist_ok=True)
            lab.write_text(f'0 {(x+x2)/(2*w)} {(y+y2)/(2*h)} {(x2-x)/w} {(y2-y)/h}\n')
    config=out/'dataset/data.yaml'
    config.write_text(f'path: {json.dumps(str((out/"dataset").resolve()))}\ntrain: images/train\nval: images/val\nnames:\n  0: odometer_display\n')
    write(out/'gold_manifest.json',approved)
    settings={'data':str(config),'imgsz':640,'epochs':args.epochs,'batch':device['batch'],'device':device['device'],
              'workers':0,'seed':7319,'deterministic':True,'patience':8,'amp':False,'plots':False,'flipud':0.,'fliplr':0.,
              'mosaic':0.,'degrees':20.,'project':str(out),'name':'training','exist_ok':False}
    write(out/'training_config.json',{'settings':settings,'trainable_sha256':digest(args.trainable),'holdout_sha256':digest(folder/'fixed_holdout.json')})
    write(out/'training_started.json',{'at':now(),'training_started':True,'success':False})
    pt.train(**settings)
    trained=out/'training/weights/best.pt'
    trained_model=YOLO(str(trained));exported=Path(trained_model.export(format='onnx',imgsz=640,nms=False,simplify=False,dynamic=False,opset=17))
    baseline=evaluate(store,model['checkpoint'],fixed);new=evaluate(store,exported,fixed)
    comparison={'baseline':baseline,'candidate':new,'promote':passes(baseline,new,args.min_gain,args.max_drop),
                'gate':{'min_mean_iou_gain':args.min_gain,'max_per_image_iou_drop':args.max_drop,'precision_recall_oversize_must_not_regress':True}}
    write(out/'holdout_comparison.json',comparison)
    candidate={'version':version,'checkpoint':str(exported.resolve()),'sha256':digest(exported),'trainable':str(trained.resolve()),
               'parent':model['version'],'metrics':new,'promoted':comparison['promote'],'trained_examples':train_names,
               'required_gold':{n:gold_signature(approved[n]) for n in train_names+val_names+list(fixed)},
               'holdout_manifest_sha256':digest(folder/'fixed_holdout.json')}
    write(out/'model.json',candidate)
    if comparison['promote']:
        records=regenerate(store,candidate,out,args.large_area)
        activate(store,candidate,records,'promote',model['version'])
    else:
        with store.db:
            store.db.execute('INSERT INTO feedback_models VALUES (?,?)',(version,json.dumps(candidate)));event(store.db,'rejected',comparison)
    print(json.dumps({'version':version,'promoted':comparison['promote'],'output':str(out)},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['status','cycle','prepare-groups','approve-groups','rollback'])
    p.add_argument('--run',type=Path,default=ROOT/'dataset/train/auto_labels');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--trainable',type=Path);p.add_argument('--version');p.add_argument('--reviewer')
    for name,default in [('batch-new',20),('min-approved',50),('min-train',30),('min-val',10),('min-holdout',10),('epochs',30)]:p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--min-gain',type=float,default=.01);p.add_argument('--max-drop',type=float,default=.02);p.add_argument('--large-area',type=float,default=.25)
    args=p.parse_args()
    if (args.run/'snapshot.json').is_file() and (args.run/'unannotated.json').is_file():
        p.error('Test annotation review is evaluation-only and cannot enter the feedback training workflow')
    if min(args.batch_new,args.min_approved,args.min_train,args.min_val,args.min_holdout,args.epochs)<1 or args.min_gain<=0 or args.max_drop<0 or not 0<args.large_area<=1:p.error('Invalid thresholds')
    # A cycle dry run reads the current DB without backup, initialization, or writes.
    if args.dry_run:
        if args.action!='cycle':p.error('Dry run is supported for cycle only')
        class Snapshot:pass
        store=Snapshot();store.folder=args.run/'reviewed'
        store.byname={r['image']:r for r in json.loads((args.run/'report.json').read_text())['images']}
        with closing(sqlite3.connect((store.folder/'review.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)) as store.db:
            cycle(store,args)
        return
    from box_review import ReviewStore
    store=ReviewStore(args.run);folder=store.folder/'feedback'
    try:
        if args.action=='status':print(json.dumps({'counts':store.counts(),'active':active(store.db),'models':[json.loads(r[0]) for r in store.db.execute('SELECT data FROM feedback_models')]},indent=2))
        elif args.action=='cycle':cycle(store,args)
        elif args.action=='prepare-groups':
            data=groups(store);write(folder/'split_groups.json',data);print('Wrote',folder/'split_groups.json')
        elif args.action=='approve-groups':
            if not args.reviewer:p.error('Reviewer required')
            path=folder/'split_groups.json';data=json.loads(path.read_text())
            if (folder/'fixed_holdout.json').exists():raise ValueError('Cannot alter frozen grouping')
            if set(data['assignments'])!=set(store.byname):raise ValueError('Incomplete grouping')
            seen=[]
            for group in data['groups']:
                parts={data['assignments'][n] for n in group['images']}
                if len(parts)!=1 or not parts<={'train','val','holdout'}:raise ValueError('Group leakage or unknown split')
                seen.extend(group['images'])
            if sorted(seen)!=sorted(store.byname):raise ValueError('Missing or duplicate group membership')
            data.update(human_group_reviewed=True,reviewer=args.reviewer,approved_at=now())
            store.write_derived(path,(json.dumps(data,indent=2)+'\n').encode())
            with store.db:event(store.db,'groups_approved',{'reviewer':args.reviewer,'sha256':digest(path)})
        elif args.action=='rollback':
            row=store.db.execute('SELECT data FROM feedback_models WHERE version=?',(args.version,)).fetchone()
            if not row:raise ValueError('Unknown model version')
            model=json.loads(row[0])
            if not model['promoted']:raise ValueError('Cannot activate a rejected checkpoint')
            if digest(model['checkpoint'])!=model['sha256']:raise ValueError('Checkpoint hash mismatch')
            previous=active(store.db)['version'];version=datetime.now(timezone.utc).strftime('rollback_%Y%m%dT%H%M%S%fZ')
            out=folder/'cycles'/version;out.mkdir(parents=True)
            records=[] if model['version']=='initial' else regenerate(store,model,out,args.large_area)
            activate(store,model,records,'rollback',previous);print('Active version:',model['version'])
    finally:store.db.close()


if __name__=='__main__':main()
