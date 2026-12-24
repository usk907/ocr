"""Versioned test-only annotations and fixed-setting evaluation; never trains."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import tkinter as tk
from tkinter import ttk
from collections import Counter

import cv2
import numpy as np
import onnx
from box_review import ReviewStore, BoxReviewer, checked_box, sha

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.detector import DisplayDetector
from scripts.eval_detector_onnx import _ap_at_iou, iou_xyxy

DATA = ROOT / 'training/detector_dataset_v2'
MODEL = Path.home() / 'Downloads/best_detector_v2.onnx'
OUTPUT = ROOT / 'training/detector_test_review'


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


def timestamp():
    return datetime.now(timezone.utc).strftime('v%Y%m%dT%H%M%S%fZ')


def read_boxes(path, w, h):
    if not path.exists():
        return []
    boxes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cls, x, y, bw, bh = line.split()
        if cls != '0':
            raise ValueError('Unexpected class: ' + str(path))
        x, y, bw, bh = map(float, (x, y, bw, bh))
        boxes.append(checked_box([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h], w, h))
    return boxes


def image(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError('Unreadable image: ' + str(path))
    return frame


def signatures(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    result = []
    for turns in range(4):
        rot = np.rot90(gray, turns)
        tiny = cv2.resize(rot, (9, 8))
        dhash = int(''.join('1' if b else '0' for b in (tiny[:,1:] > tiny[:,:-1]).ravel()), 2)
        dct = cv2.dct(cv2.resize(rot, (32,32)).astype(np.float32))[:8,:8].ravel()[1:]
        phash = int(''.join('1' if b else '0' for b in dct > np.median(dct)), 2)
        result.append((dhash, phash))
    return result


def inventory(dataset):
    rows = []
    for path in sorted((dataset/'images').rglob('*')):
        if path.suffix.lower() not in ('.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'):
            continue
        frame = image(path); h,w = frame.shape[:2]
        split = path.parent.name
        label = dataset/'labels'/split/(path.stem+'.txt')
        rows.append({'image':path.name,'split':split,'sha256':sha(path),'dimensions':[w,h],
                     'path':str(path.relative_to(dataset)), 'label':str(label.relative_to(dataset)),
                     'label_sha256':sha(label) if label.is_file() else None,
                     'signatures':signatures(frame)})
    return rows


def leakage(rows, manifest):
    groups = {r['file']:r.get('split_group') for r in manifest}
    findings = []
    for i,a in enumerate(rows):
        for b in rows[:i]:
            if a['split']==b['split'] or 'test' not in (a['split'],b['split']):
                continue
            reasons = []
            if a['sha256']==b['sha256']: reasons.append('identical_sha256')
            if groups.get(a['image']) and groups.get(a['image'])==groups.get(b['image']): reasons.append('declared_group')
            if min((x[0]^y[0]).bit_count() for x in a['signatures'] for y in b['signatures'])<=4: reasons.append('rotation_dhash')
            if min((x[1]^y[1]).bit_count() for x in a['signatures'] for y in b['signatures'])<=5: reasons.append('rotation_phash')
            if reasons: findings.append({'test':a['image'] if a['split']=='test' else b['image'],
                                         'other':b['path'] if a['split']=='test' else a['path'],'reasons':reasons})
    return findings


def prepare(dataset, output, model):
    dataset=dataset.resolve(); model=model.resolve()
    manifest=list(csv.DictReader((dataset/'export_manifest.csv').open(encoding='utf-8')))
    rows=inventory(dataset); test=[r for r in rows if r['split']=='test']
    known={r['file']:r for r in manifest if r['split']=='test'}
    findings=leakage(rows,manifest)
    version=output/timestamp(); version.mkdir(parents=True)
    queue=[]; verified={}
    for r in test:
        w,h=r['dimensions']; boxes=read_boxes(dataset/r['label'],w,h)
        if boxes:
            prior=known.get(r['image'],{})
            if prior.get('approved_by_human')!='True' or prior.get('sha256')!=r['sha256']:
                raise ValueError('Positive label lacks verified provenance: '+r['image'])
            verified[r['image']]=boxes
        else:
            queue.append({'image':r['image'],'sha256':r['sha256'],'inference_dimensions':[w,h],
                          'detections':[],'status':'unannotated_test'})
        dest=version/'original_labels'/Path(r['label']).name
        dest.parent.mkdir(exist_ok=True)
        if (dataset/r['label']).exists():shutil.copy2(dataset/r['label'],dest)
    write(version/'snapshot.json',{'dataset':str(dataset),'inventory':rows,'verified_original_boxes':verified,
                                    'leakage_candidates':findings,'model':str(model),'model_sha256':sha(model)})
    write(version/'report.json',{'images':queue})
    write(version/'config.json',{'source':str(dataset/'images/test'),'model':None,'model_sha256':None})
    write(version/'unannotated.json',[r['image'] for r in queue])
    write(version/'leakage.json',{'method':'SHA256, known groups, rotation-aware dHash <=4 and pHash <=5; possible matches excluded from corrected scoring','matches':findings})
    print(json.dumps({'version':str(version),'test_images':len(test),'existing_verified':len(verified),
                      'unannotated':len(queue),'leakage_candidates':len(findings)},indent=2))
    return version


def verify_snapshot(snapshot):
    dataset=Path(snapshot['dataset'])
    current=inventory(dataset)
    # JSON turns tuples into lists, so compare canonical JSON representations.
    if json.dumps(current,sort_keys=True)!=json.dumps(snapshot['inventory'],sort_keys=True):
        raise ValueError('Dataset image/label inventory changed; evaluation halted')
    if sha(snapshot['model'])!=snapshot['model_sha256']:
        raise ValueError('Checkpoint changed')


def metrics(records):
    ap,p,r=_ap_at_iou(records,.5)
    tp=fp=0
    for rec in records:
        remaining=list(rec['gt_boxes'])
        for pred in sorted(rec['preds'],key=lambda d:-d['score']):
            values=[iou_xyxy(pred['xyxy'],g) for g in remaining]
            if values and max(values)>=.5:
                tp+=1;remaining.pop(values.index(max(values)))
            else:fp+=1
    return {'images':len(records),'positive_images':sum(bool(r['gt_boxes']) for r in records),
            'precision':p,'recall':r,'mAP50':ap,'mAP50_95':round(float(np.mean([_ap_at_iou(records,t)[0] for t in np.linspace(.5,.95,10)])),4),
            'true_positives':tp,'false_positives':fp,'false_negatives':sum(len(r['gt_boxes']) for r in records)-tp}


def overlay(frame, record, dest, status):
    for b in record['gt_boxes']:
        x,y,x2,y2=map(round,b);cv2.rectangle(frame,(x,y),(x2,y2),(0,255,0),2)
    for d in record['preds']:
        x,y,x2,y2=map(round,d['xyxy']);cv2.rectangle(frame,(x,y),(x2,y2),(0,0,255),2)
        cv2.putText(frame,f"{d['score']:.2f}",(x,max(15,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
    cv2.putText(frame,status,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,180,0),2)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(dest),frame):raise ValueError('Overlay write failed')


def match_predictions(record):
    unmatched = set(range(len(record['gt_boxes'])))
    matches = {}
    for index in sorted(range(len(record['preds'])), key=lambda i: -record['preds'][i]['score']):
        pred = record['preds'][index]
        best = max(unmatched, key=lambda j: iou_xyxy(pred['xyxy'], record['gt_boxes'][j]), default=None)
        if best is not None and iou_xyxy(pred['xyxy'], record['gt_boxes'][best]) >= .5:
            unmatched.remove(best)
            matches[index] = best
    return matches, unmatched


def error_overlay(frame, original, corrected, dest):
    old_matches, _ = match_predictions(original)
    new_matches, missed = match_predictions(corrected)
    categories = Counter()
    for index, box in enumerate(corrected['gt_boxes']):
        x,y,x2,y2 = map(round,box)
        color = (0,165,255) if index in missed else (0,255,0)
        cv2.rectangle(frame,(x,y),(x2,y2),color,2)
        if index in missed:
            cv2.putText(frame,'MISSED GT',(x,max(15,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1)
    for index, pred in enumerate(corrected['preds']):
        if index in new_matches:
            category = 'matched' if index in old_matches else 'recovered_missing_annotation'
        else:
            category = 'genuine_false_positive'
        categories[category] += 1
        x,y,x2,y2 = map(round,pred['xyxy'])
        color = {'matched':(0,255,0),'recovered_missing_annotation':(255,255,0),'genuine_false_positive':(0,0,255)}[category]
        cv2.rectangle(frame,(x,y),(x2,y2),color,2)
        cv2.putText(frame,f'{category} {pred["score"]:.2f}',(x,max(15,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
    categories['missed_ground_truth'] = len(missed)
    if categories['genuine_false_positive'] or categories['recovered_missing_annotation'] or missed:
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(dest),frame):raise ValueError('Error overlay write failed')
    return dict(categories)


def evaluate(run, baseline_only=False):
    snap=json.loads((run/'snapshot.json').read_text());verify_snapshot(snap)
    store=ReviewStore(run)
    try:decisions=store.decisions(); counts=store.counts()
    finally:store.db.close()
    if not baseline_only and (counts['remaining'] or counts['skipped']):
        raise ValueError('Complete manual decisions for every queued image before corrected evaluation')
    model=Path(snap['model']); metadata={p.key:p.value for p in onnx.load(str(model)).metadata_props}
    import ast
    if ast.literal_eval(metadata['names'])!={0:'odometer_display'}:raise ValueError('Unexpected checkpoint classes')
    detector=DisplayDetector(model,threshold=.35,input_size=640,nms_threshold=.45,limit=5)
    out=run/'evaluations'/timestamp();out.mkdir(parents=True)
    excluded={r['test'] for r in snap['leakage_candidates']};original=[];corrected=[];matched_original=[];all_records=[];error_counts=Counter()
    for row in snap['inventory']:
        if row['split']!='test':continue
        name=row['image'];frame=image(Path(snap['dataset'])/row['path'])
        preds=[{'score':d['score'],'xyxy':[d['box'][0],d['box'][1],d['box'][0]+d['box'][2],d['box'][1]+d['box'][3]]} for d in detector.detect(frame)]
        old={'file':name,'gt_boxes':snap['verified_original_boxes'].get(name,[]),'preds':preds};original.append(old)
        overlay(frame.copy(),old,out/'original_overlays'/name,'Original annotation')
        if baseline_only:continue
        decision=decisions.get(name);status=decision['status'] if decision else 'verified_original'
        record={**old,'gt_boxes':old['gt_boxes'] if not decision else [checked_box(decision['final_box'],*row['dimensions'])] if decision['reviewer_approved'] else []}
        eligible=name not in excluded and status in ('verified_original','approved','corrected','no_display')
        if eligible:
            corrected.append(record);matched_original.append(old)
            label=out/'evaluation_dataset/labels/test'/Path(name).with_suffix('.txt');label.parent.mkdir(parents=True,exist_ok=True)
            w,h=row['dimensions'];label.write_text(''.join(f'0 {(x+x2)/(2*w):.10f} {(y+y2)/(2*h):.10f} {(x2-x)/w:.10f} {(y2-y)/h:.10f}\n' for x,y,x2,y2 in record['gt_boxes']))
            target=out/'evaluation_dataset/images/test'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(Path(snap['dataset'])/row['path'],target)
            categories=error_overlay(frame.copy(),old,record,out/'error_overlays'/name)
            error_counts.update(categories)
            record['error_categories']=categories
        overlay(frame.copy(),record,out/'corrected_overlays'/name,status if eligible else 'EXCLUDED: '+status)
        all_records.append({**record,'status':status,'eligible':eligible,'leakage_flag':name in excluded})
    report={'model_sha256':snap['model_sha256'],'settings':{'confidence':.35,'nms':.45,'input_size':640,'limit':5},
            'original_all_36_assuming_missing_background':metrics(original),'review_counts':counts,'baseline_only':baseline_only}
    if not baseline_only:
        report.update(corrected=metrics(corrected),original_same_eligible_subset=metrics(matched_original),
                      excluded_images=[r['file'] for r in all_records if not r['eligible']],
                      error_classification=dict(error_counts))
        write(out/'per_image.json',all_records)
    else:write(out/'per_image.json',original)
    write(out/'report.json',report);print(json.dumps({'output':str(out),**report},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','review','status','baseline','evaluate'])
    p.add_argument('--run',type=Path);p.add_argument('--dataset',type=Path,default=DATA);p.add_argument('--output',type=Path,default=OUTPUT);p.add_argument('--model',type=Path,default=MODEL)
    p.add_argument('--smoke-test',action='store_true')
    a=p.parse_args()
    if a.action=='prepare':prepare(a.dataset,a.output,a.model);return
    if not a.run:p.error('--run required')
    if a.action in ('baseline','evaluate'):evaluate(a.run,a.action=='baseline');return
    store=ReviewStore(a.run)
    if a.action=='status':print(json.dumps(store.counts(),indent=2));store.db.close();return
    root=tk.Tk()
    if a.smoke_test:root.withdraw()
    ttk.Label(root,text='Draw only the cumulative odometer reading window (ODO / total mileage). Exclude speedometer, trip A/B, gear and clock. If identity is unclear, use Uncertain.',wraplength=1350).pack(fill='x',pady=5)
    app=BoxReviewer(root,store)
    root.title('Test annotation review — odometer reading only')
    app.confirm.set(False)
    root.update()
    print('Test review opened:',app.row['image'],flush=True)
    if a.smoke_test:app.close();return
    root.mainloop()


if __name__=='__main__':main()
