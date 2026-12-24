"""Prepare and export a hash-checked odometer review dataset; no AI approval."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from decimal import Decimal, InvalidOperation

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'training/ground_truth/verified_200'
MASTER=ROOT/'training/ground_truth/v1_reconciled_master.json'
STATES={'human_verified','ai_proposed','needs_review','unreadable'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def replace_with_retry(tmp,path):
    for attempt in range(12):
        try:
            os.replace(tmp,path)
            return
        except PermissionError:
            if attempt==11:raise
            # Windows may briefly deny rename while another process reads a checkpoint.
            time.sleep(.15)


def atomic_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf8')
    replace_with_retry(tmp,path)


def hash_bytes(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dhash(image):
    small=cv2.resize(image,(9,8),interpolation=cv2.INTER_AREA)
    bits=(small[:,1:]>small[:,:-1]).ravel()
    return int(''.join('1' if b else '0' for b in bits),2)


def rotation_hashes(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    return [dhash(np.rot90(gray,k)) for k in range(4)]


def near(a,b):
    return any((x^y).bit_count()<=4 for x in a for y in b)


def inventory(master):
    by_sha={r['sha256']:r for r in master}
    labels={}
    for row in master:
        if row.get('verified') and row.get('reading'):
            labels[row['sha256']]={'reading':row['reading'],'source':row['annotation_source'],'reviewer':'historical human review (identity unavailable)'}
    historical=[]
    path=ROOT/'benchmarks/additional_recovery_v1/verified_ground_truth.csv'
    with path.open(encoding='utf8') as stream:
        for r in csv.DictReader(stream):
            if r['verified']=='True' and r.get('expected_text'):
                historical.append({'image':r['image'],'sha256':r['sha256'],'reading':r['expected_text'],'in_master':r['sha256'] in by_sha,'source':str(path.relative_to(ROOT))})
    for item in historical:
        if item['in_master']:
            existing=labels.get(item['sha256'])
            if existing and existing['reading']!=item['reading']:
                raise ValueError('Conflicting exact human strings: '+item['image'])
            labels[item['sha256']]={'reading':item['reading'],'source':item['source'],'reviewer':'historical human review (identity unavailable)'}
    reconciled=read_json(ROOT/'benchmarks/phase_implementation_20261221/phase2_data/ground_truth_reconciled.json')
    reconciled_verified=[r for r in reconciled if r['status']=='verified_numeric']
    for row in reconciled_verified:
        if row['sha256'] in by_sha and row['sha256'] not in labels and row.get('raw_digits'):
            labels[row['sha256']]={'reading':row['raw_digits'],'source':'reconciled human evidence','reviewer':'historical human review (identity unavailable)'}
    # A queue is only human evidence after an explicit manual save.
    queue_sources=[]
    for path in sorted((ROOT/'training/ground_truth').glob('review_queue_200*.json')):
        q=read_json(path); queue_sources.append({'path':str(path.relative_to(ROOT)),'status':dict(Counter(r['status'] for r in q))})
        for row in q:
            if row.get('verified') and row.get('status')=='verified' and row.get('annotation_source')=='manual' and row.get('reading') and row['sha256'] in by_sha:
                existing=labels.get(row['sha256'])
                if existing and existing['reading']!=row['reading']:
                    raise ValueError('Conflicting manual reading: '+row['image'])
                labels[row['sha256']]={'reading':row['reading'],'source':str(path.relative_to(ROOT)),'reviewer':row.get('reviewer','historical manual reviewer (identity unavailable)')}
    return labels,{'master_verified':sum(r.get('verified',False) for r in master),'reading_csv_verified':historical,'verified_reconciled_count':len(reconciled_verified),'reconciled_without_exact_string':[r['image'] for r in reconciled_verified if r['sha256'] in by_sha and r['sha256'] not in labels],'manual_queue_sources':queue_sources,'unique_exact_verified_in_master':len(labels)}


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    destination=OUT/'annotations.json'
    if destination.exists():
        raise FileExistsError('Preserving existing verified_200 annotations; use --report or labeling resume')
    master=read_json(MASTER); labels,source_inventory=inventory(master)
    master_by_hash={r['sha256']:r for r in master}
    signatures={}; mismatches=[]
    for row in master:
        path=ROOT/row['rel_path']; data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=row['sha256']:
            mismatches.append(row['image']);continue
        img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if img is None: raise ValueError('Unreadable file: '+row['image'])
        signatures[row['sha256']]=rotation_hashes(img)
    if mismatches: raise ValueError('Hash mismatches: '+repr(mismatches))
    parent={r['sha256']:r['sha256'] for r in master}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b): parent[find(b)]=find(a)
    pairs=[]
    for i,a in enumerate(master):
        for b in master[i+1:]:
            if a['cluster_id']==b['cluster_id'] or near(signatures[a['sha256']],signatures[b['sha256']]):
                union(a['sha256'],b['sha256']);pairs.append({'a':a['image'],'b':b['image'],'a_split':a['split'],'b_split':b['split']})
    cluster_splits=defaultdict(set)
    for r in master:cluster_splits[find(r['sha256'])].add(r['split'])
    cross_split={g for g,splits in cluster_splits.items() if len(splits)>1}
    detector_train=set()
    for path in (ROOT/'training/detector_dataset/export_manifest.csv',ROOT/'training/detector_dataset_v2/export_manifest.csv'):
        if path.exists():
            with path.open(encoding='utf8') as stream:
                detector_train.update(find(r['sha256']) for r in csv.DictReader(stream) if r['split']=='train' and r['sha256'] in master_by_hash)
    selected=[]; seen=set();excluded=[]
    def add(r,stratum):
        group=find(r['sha256'])
        if group in seen or group in cross_split or (r['split']!='train' and group in detector_train):
            excluded.append({'image':r['image'],'reason':'duplicate component or cross-split leakage risk','historical_verified':r['sha256'] in labels});return False
        seen.add(group); human=labels.get(r['sha256']);status='human_verified' if human else ('unreadable' if r['status']=='unreadable' else 'needs_review')
        selected.append({'id':r['sha256'][:16],'image':r['image'],'image_path':r['rel_path'],'sha256':r['sha256'],'split':r['split'],'odometer_type':r['category'],'selection_stratum':stratum,'quality_tags':r['quality_tags'],'cluster_id':r['cluster_id'],'perceptual_cluster':group,'exact_mileage':human['reading'] if human else None,'ground_truth_source':human['source'] if human else (r['annotation_source'] if status=='unreadable' else None),'review_status':status,'approved':bool(human),'reviewer':human['reviewer'] if human else ( 'historical human review (identity unavailable)' if status=='unreadable' else None),'reviewed_at':None,'notes':r.get('notes',''),'ocr_proposal':None,'confidence':None,'evidence':None,'crop_path':None,'ocr_complete':False})
        return True
    for r in master:
        if r['sha256'] in labels:
            add(r,'digital' if r['category']=='digital_odometer' else 'mechanical' if r['category']=='analog_odometer' else 'difficult')
    for r in master:
        if r['status']=='unreadable':add(r,'difficult')
    # Use the existing representative queue; round-robin splits, lighting and baseline detector outcome.
    prior=read_json(ROOT/'training/ground_truth/review_queue_200_deduplicated.json')
    queue_hashes={r['sha256'] for r in prior}
    def fill(stratum,target,category):
        pool=[r for r in master if r['status']=='unlabeled' and r['sha256'] not in labels and (category is None or r['category']==category)]
        if stratum=='difficult':
            pool.sort(key=lambda r:(not ('blur' in r['quality_tags'] or 'glare' in r['quality_tags'] or r['baseline_det_status']!='success'),r['sha256'] not in queue_hashes,r['sha256']))
        else:pool.sort(key=lambda r:(r['sha256'] not in queue_hashes,r['sha256']))
        buckets=defaultdict(list)
        for r in pool:
            buckets[(r['split'],'night' if 'night' in r['quality_tags'] else 'day',r['baseline_det_status']=='success')].append(r)
        while sum(r['selection_stratum']==stratum for r in selected)<target and any(buckets.values()):
            for key in sorted(buckets):
                while buckets[key]:
                    r=buckets[key].pop(0)
                    if add(r,stratum):break
                if sum(r['selection_stratum']==stratum for r in selected)>=target:break
    fill('digital',80,'digital_odometer');fill('mechanical',80,'analog_odometer');fill('difficult',40,None)
    assert len(selected)==200 and len({r['sha256'] for r in selected})==200 and len({r['perceptual_cluster'] for r in selected})==200
    assert all(len(cluster_splits[r['perceptual_cluster']])==1 for r in selected)
    atomic_json(destination,selected)
    atomic_json(OUT/'duplicates_report.json',{'master_files_checked':len(master),'exact_hash_mismatches':mismatches,'exact_duplicate_hash_records':len(master)-len(master_by_hash),'perceptual_method':'64-bit luminance dHash, all four rotations, Hamming <=4; union existing master clusters','near_pairs':pairs,'cross_split_components_count':len(cross_split),'selected_unique_sha256':len(selected),'selected_unique_perceptual_components':len({r['perceptual_cluster'] for r in selected}),'selected_cross_split_components':0,'selected_holdout_detector_train_components':0,'excluded_historical_labels':[r for r in excluded if r['historical_verified']],'source_inventory':source_inventory})
    export(selected)
    print('Prepared',len(selected),Counter(r['review_status'] for r in selected),Counter(r['selection_stratum'] for r in selected),flush=True)


def metric(rows):
    n=len(rows); correct=[]
    def exact(r):
        try:return Decimal(r['evidence']['baseline_prediction'] or '')==Decimal(r['exact_mileage'])
        except (InvalidOperation,TypeError):return False
    for r in rows:correct.append(exact(r))
    latency=sorted(r['evidence']['endpoint_ms'] for r in rows)
    preds=[(r['evidence']['baseline_prediction'],r['exact_mileage']) for r in rows]
    return {'n':n,'exact_numeric':sum(correct),'exact_string':sum(p==e for p,e in preds),'leading_digit_and_integer_width':sum(bool(p) and p[0]==e[0] and len(p.split('.')[0])==len(e.split('.')[0]) for p,e in preds),'decimal_presence_and_fraction_width':sum(bool(p) and ('.' in p,len(p.partition('.')[2]))==('.' in e,len(e.partition('.')[2])) for p,e in preds),'accepted':sum(r['evidence']['accepted'] for r in rows),'false_accepted':sum(r['evidence']['accepted'] and not c for r,c in zip(rows,correct)),'review_decision':sum(r['evidence']['decision']['state']=='review' for r in rows),'retake_decision':sum(r['evidence']['decision']['state']=='retake' for r in rows),'dashboard_retake':sum(r['evidence']['redo'] for r in rows),'median_ms':round(float(np.median(latency)),2) if n else None,'p95_ms':latency[math.ceil(.95*n)-1] if n else None}


def export(rows):
    # JSON is the canonical checkpoint; CSV, progress and verified-only manifest are derived exports.
    status=Counter(r['review_status'] for r in rows)
    approved=[r for r in rows if r['review_status']=='human_verified' and r['approved'] and r['exact_mileage'] is not None]
    measured=[r for r in approved if r['ocr_complete'] and r['evidence'] is not None]
    historical=lambda r: r.get('historical_human_verified',r['reviewed_at'] is None and bool(r['approved']))
    counts={'selected':len(rows),'with_ocr_proposal':sum(bool(r['ocr_proposal']) for r in rows),'ocr_completed':sum(r['ocr_complete'] for r in rows),'existing_human_verified':sum(historical(r) for r in approved),'newly_human_approved':sum(not historical(r) for r in approved),'awaiting_review':sum(r['review_status'] in ('ai_proposed','needs_review') for r in rows),'unreadable':status['unreadable'],'verified_benchmark_size':len(approved),'verified_benchmark_measured':len(measured),'states':dict(status),'strata':dict(Counter(r['selection_stratum'] for r in rows)),'types':dict(Counter(r['odometer_type'] for r in rows)),'splits':dict(Counter(r['split'] for r in rows)),'crop_count':sum(bool(r['crop_path']) for r in rows)}
    atomic_json(OUT/'review_status.json',counts)
    atomic_json(OUT/'verified_benchmark.json',[{k:r[k] for k in ('image_path','sha256','split','odometer_type','exact_mileage','ground_truth_source','reviewer','reviewed_at','approved','review_status')} for r in approved])
    metrics={scope:metric([r for r in measured if scope=='all' or r['odometer_type']==scope]) for scope in ('all','digital_odometer','analog_odometer','unknown_odometer')}
    atomic_json(OUT/'baseline_verified_metrics.json',metrics)
    cols=['id','image','image_path','sha256','split','odometer_type','selection_stratum','exact_mileage','ground_truth_source','review_status','approved','reviewer','reviewed_at','notes','ocr_proposal','confidence','crop_path','ocr_complete','evidence']
    tmp=OUT/'annotations.csv.tmp'
    with tmp.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=cols,extrasaction='ignore');writer.writeheader()
        for r in rows:writer.writerow({**r,'evidence':json.dumps(r['evidence'],ensure_ascii=False) if r['evidence'] else ''})
    replace_with_retry(tmp,OUT/'annotations.csv')
    lines=['# Odometer label quality report','','The exact mileage field is populated only by historical or explicitly human-approved readings. OCR confidence and crop agreement are review evidence. AI proposals are excluded from verified accuracy.','', '| Count | Value |','|---|---:|']
    lines += [f'| {k.replace("_"," ")} | {v} |' for k,v in counts.items() if isinstance(v,int)]
    lines+=['','## Verified-only baseline results','','| Type | N | Exact numeric | Exact string | Correct leading and integer width | Decimal placement | Accepted | False accepted | Review | Retake | Median ms | P95 ms |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for scope,m in metrics.items():lines.append('| '+scope+' | '+' | '.join(str(m[k]) for k in ('n','exact_numeric','exact_string','leading_digit_and_integer_width','decimal_presence_and_fraction_width','accepted','false_accepted','review_decision','retake_decision','median_ms','p95_ms'))+' |')
    risks=Counter(flag for r in rows for flag in (r.get('evidence') or {}).get('risk_flags',[]))
    sources=Counter((r.get('evidence') or {}).get('crop_geometry',{}).get('source','pending') for r in rows)
    unreadable=[r for r in rows if r['review_status']=='unreadable' and r['ocr_complete']]
    lines+=['','The leading metric requires the first digit and integer width to agree. Decimal placement compares the point presence and fractional width. Missing proposals are failures. The baseline used the unchanged V2 analyzer and public serializer through the local ASGI HTTP endpoint. A single-process run provides observational latency.','',f'Publicly accepted on explicitly unreadable cases: {sum(r["evidence"]["accepted"] for r in unreadable)}/{len(unreadable)}. These cases have no numeric ground truth and are excluded from mileage accuracy.','', '## Review evidence and crop audit','','| Flag (overlap allowed) | Count |','|---|---:|']
    lines += [f'| {k} | {v} |' for k,v in sorted(risks.items())]
    lines += ['','| Localization source | Count |','|---|---:|']+[f'| {k} | {v} |' for k,v in sorted(sources.items())]
    lines += ['', 'The 200-image pool is a review dataset. Only the verified benchmark manifest may be used for independent accuracy. Known perceptual duplicates and cross-split components were excluded; unknown vehicle-level or external pretraining overlap remains possible. Crop bounds are proposals unless explicitly sourced from human-approved display geometry. Two RapidOCR crop passes use different preprocessing of the same image and model, so their agreement remains provisional. Additional independent recognizer observations, where available, are also review evidence.']
    (OUT/'label_quality_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--report',action='store_true');args=ap.parse_args()
    if args.report:export(read_json(OUT/'annotations.json'))
    else:prepare()
