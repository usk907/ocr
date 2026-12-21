import csv,hashlib,json,uuid
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np
from store import sha
from geometry import load_raw,transform,render,points,rectified_crop

def clusters(rows):
    parent={r['id']:r['id'] for r in rows}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):parent[find(b)]=find(a)
    near=[];exact=[]
    for i,a in enumerate(rows):
        for b in rows[:i]:
            if a['sha']==b['sha']:exact.append([a['id'],b['id']]);union(a['id'],b['id'])
            elif (int(a['dhash'],2)^int(b['dhash'],2)).bit_count()<=4:
                near.append([a['id'],b['id']]);union(a['id'],b['id'])
    for field in ('vehicle_group','dashboard_group'):
        seen={}
        for r in rows:
            key=r['annotation'].get(field,'').strip()
            if key:
                if key in seen:union(seen[key],r['id'])
                seen[key]=r['id']
    grouped={}
    for r in rows:grouped.setdefault(find(r['id']),[]).append(r['id'])
    return list(grouped.values()),{'exact_pairs':exact,'near_pairs':near,'image_index':{r['id']:r['path'] for r in rows},'near_duplicate_method':'EXIF-normalized 64-bit dHash Hamming <=4; conservative candidates, not semantic proof'}

def benchmark(store,path):
    data=json.loads(Path(path).read_text(encoding='utf-8-sig'));entries=data.get('images') if isinstance(data,dict) else data
    if not isinstance(entries,list) or len(entries)!=20:raise ValueError('Exactly20 benchmark entries required')
    rows=store.images();ids=[]
    for e in entries:
        relative=e if isinstance(e,str) else e.get('relative_path',e.get('path'))
        if not relative:raise ValueError('Benchmark relative path missing')
        relative=relative.replace('\\','/')
        matches=[r for r in rows if r['path']==relative]
        if not matches:matches=[r for r in rows if Path(r['path']).name==Path(relative).name]
        if len(matches)!=1:raise ValueError('Benchmark image missing or ambiguous: '+relative)
        r=matches[0]
        if sha(store.image_path(r))!=r['sha']:raise ValueError('Benchmark hash changed')
        if isinstance(e,dict) and e.get('sha256') and e['sha256']!=r['sha']:raise ValueError('Benchmark declared hash mismatch')
        ids.append(r['id'])
    if len(set(ids))!=20:raise ValueError('Duplicate benchmark image')
    store.setmeta('benchmark_ids',ids);store.setmeta('split_reviewed',False)
    return {'ids':ids,'manifest_sha256':sha(path)}

def split_plan(store,assignments=None,reviewed=False):
    rows=store.images();groups,report=clusters(rows);dev=set(store.meta('benchmark_ids',[]))
    if len(dev)!=20:raise ValueError('Import and verify fixed20 benchmark manifest before planning splits')
    mapping={};previous=store.meta('splits',{})
    for ids in groups:
        supplied={assignments[i] for i in ids if assignments and i in assignments}
        if len(supplied)>1:raise ValueError('Conflicting assignments within duplicate/vehicle/dashboard component')
        key=min(store.get(i)['sha'] for i in ids);bucket=int(key[:8],16)%100
        prior={previous[i] for i in ids if i in previous}
        part=next(iter(supplied)) if supplied else next(iter(prior)) if len(prior)==1 else 'train' if bucket<80 else 'val' if bucket<90 else 'test'
        if part not in ('train','val','test'):raise ValueError('Unknown partition')
        if set(ids)&dev and part=='test':
            if supplied:raise ValueError('Development benchmark cannot enter independent test')
            part='val'
        mapping.update({i:part for i in ids})
    with store.db() as db:
        db.execute('BEGIN IMMEDIATE')
        current=[store.unpack(r) for r in db.execute('SELECT * FROM images ORDER BY path').fetchall()]
        if fingerprint(current)!=fingerprint(rows):raise ValueError('Annotations changed during split planning; retry review')
        for key,value in [('splits',mapping),('split_reviewed',bool(reviewed)),('split_fingerprint',fingerprint(rows))]:
            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',(key,json.dumps(value)))
    return {'assignments':mapping,'components':groups,'duplicate_report':report,'reviewed':reviewed,'counts':dict(Counter(mapping.values()))}

def fingerprint(rows):return hashlib.sha256(json.dumps([(r['id'],r['sha'],r['version']) for r in rows]).encode()).hexdigest()

def export(store,obb=False):
    rows=store.images();mapping=store.meta('splits',{});dev=set(store.meta('benchmark_ids',[]))
    if not store.meta('split_reviewed',False) or store.meta('split_fingerprint')!=fingerprint(rows):raise ValueError('Review vehicle/dashboard grouping and finalize current splits before export')
    if len(dev)!=20:raise ValueError('Fixed20 benchmark protection missing')
    groups,duplicate_report=clusters(rows)
    if set(mapping)!={r['id'] for r in rows}:raise ValueError('Incomplete split assignments')
    if any(len({mapping[i] for i in ids})!=1 for ids in groups):raise ValueError('Duplicate/group split leakage')
    if any(mapping[i]=='test' for i in dev):raise ValueError('Development benchmark leakage')
    destination=store.directory/'exports'/uuid.uuid4().hex;staging=destination.with_name(destination.name+'.incomplete');staging.mkdir(parents=True)
    master=[];recognition={part:[] for part in ('train','val','test')};counts=Counter();excluded=[]
    for r in rows:
        a=r['annotation'];part=mapping[r['id']];master.append({**r,'split':part})
        if not a['human_verified']:excluded.append({'id':r['id'],'reason':'not_human_verified'});continue
        source=store.image_path(r)
        if sha(source)!=r['sha']:raise ValueError('Original image hash changed: '+r['path'])
        raw=load_raw(source);m,size=transform(r['w'],r['h'],r['exif'],a['orientation'],a['fine_angle']);corrected=render(raw,m,size)
        W,H=size;identity=r['id'];label='';q=None
        if not a['hard_negative']:
            if a['polygon']:q=points(a['polygon'],m)
            else:
                x,y,x2,y2=a['bbox'];q=points([[x,y],[x2,y],[x2,y2],[x,y2]],m)
            lo=q.min(0);hi=q.max(0);cx,cy=(lo+hi)/2;bw,bh=hi-lo
            label=f'0 {cx/W:.9f} {cy/H:.9f} {bw/W:.9f} {bh/H:.9f}\n'
        for base in ['yolo']+(['yolo_obb'] if obb and (a['hard_negative'] or a['polygon']) else []):
            imgdir=staging/base/'images'/part;labdir=staging/base/'labels'/part;imgdir.mkdir(parents=True,exist_ok=True);labdir.mkdir(parents=True,exist_ok=True)
            Image.fromarray(corrected).save(imgdir/(identity+'.png'))
            output=label
            if base=='yolo_obb' and q is not None:output='0 '+' '.join(f'{float(v):.9f}' for v in (q/np.array([W,H])).ravel())+'\n'
            (labdir/(identity+'.txt')).write_text(output)
        counts['detection']+=1
        if a['hard_negative']:counts['hard_negatives']+=1
        elif a['readable'] and a['digits'] and a['mileage']!='':
            crop=rectified_crop(corrected,q);cropdir=staging/'openocr'/'crops'/part;cropdir.mkdir(parents=True,exist_ok=True)
            Image.fromarray(crop).save(cropdir/(identity+'.png'))
            recognition[part].append(f'crops/{part}/{identity}.png\t{a["digits"]}\n');counts['recognition']+=1
        else:counts['unreadable_detection_only']+=1
    for part,lines in recognition.items():
        (staging/'openocr').mkdir(exist_ok=True);(staging/'openocr'/f'{part}.txt').write_text(''.join(lines),encoding='utf-8')
    for base in ['yolo']+(['yolo_obb'] if obb else []):
        folder=staging/base;folder.mkdir(exist_ok=True)
        for part in recognition:
            (folder/'images'/part).mkdir(parents=True,exist_ok=True);(folder/'labels'/part).mkdir(parents=True,exist_ok=True)
        (folder/'data.yaml').write_text('train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: odometer\n')
    (staging/'master.json').write_text(json.dumps(master,indent=2,ensure_ascii=False),encoding='utf-8')
    with (staging/'master.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['id','path','sha','w','h','split']+list(rows[0]['annotation'] if rows else {})
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in master:writer.writerow({**{k:r[k] for k in ('id','path','sha','w','h','split')},**{k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r['annotation'].items()}})
    reports={'quality_report':{'export_counts':dict(counts),'excluded':excluded,'invalid_inputs':store.meta('invalid_images',[])},
        'coverage_report':{'total':len(rows),'verified':sum(r['annotation']['human_verified'] for r in rows),'status':dict(Counter(r['annotation']['status'] for r in rows))},
        'duplicate_report':duplicate_report,'split_integrity_report':{'passed':True,'benchmark20_excluded_from_test':True,'components':groups,'assignments':mapping,'reviewed':True}}
    for name,data in reports.items():(staging/(name+'.json')).write_text(json.dumps(data,indent=2))
    if fingerprint(store.images())!=fingerprint(rows) or not store.meta('split_reviewed',False):raise ValueError('Annotations changed during export; incomplete output retained for inspection, retry after reviewing splits')
    staging.rename(destination);return str(destination)
