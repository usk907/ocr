"""Isolated, resumable production-detector proposals. Never approves labels."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnx
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.detector import DisplayDetector

SUPPORTED = {'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def exclusive(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data: raise ValueError('Refusing to overwrite: '+str(path))
        return
    with path.open('xb') as f: f.write(data)


def json_bytes(data): return (json.dumps(data,indent=2)+'\n').encode()


def valid_label(path):
    rows=path.read_text().splitlines()
    if len(rows)!=1: raise ValueError('Expected exactly one target box')
    parts=rows[0].split()
    if len(parts)!=5 or parts[0]!='0': raise ValueError('Invalid target class/format')
    x,y,w,h=map(float,parts[1:])
    if not np.isfinite([x,y,w,h]).all() or not (0<w<=1 and 0<h<=1 and
        -1e-9<=x-w/2<=x+w/2<=1+1e-9 and -1e-9<=y-h/2<=y+h/2<=1+1e-9):
        raise ValueError('Invalid normalized box')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=ROOT/'dataset/train/train')
    p.add_argument('--output',type=Path,default=ROOT/'dataset/train/auto_labels')
    p.add_argument('--model',type=Path,default=ROOT/'runs/odo_detector/weights/best.onnx')
    p.add_argument('--conf',type=float,default=.35)
    p.add_argument('--review-conf',type=float,default=.10,help='Retain weaker candidates in review report')
    p.add_argument('--nms',type=float,default=.45)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    source,output,model=a.source.resolve(),a.output.resolve(),a.model.resolve()
    if not source.is_dir() or not model.is_file():p.error('Source directory and local model must exist')
    if output==source or output.is_relative_to(source):p.error('Output must be outside source')
    if not 0<a.review_conf<=a.conf<=1 or not 0<a.nms<=1:p.error('Invalid confidence/NMS thresholds')
    m=onnx.load(str(model));meta={v.key:v.value for v in m.metadata_props}
    if ast.literal_eval(meta.get('names','{}'))!={0:'odometer_display'}:
        p.error('Checkpoint class mapping must be exactly {0: odometer_display}')
    shape=[d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    if shape!=[1,3,a.imgsz,a.imgsz]:p.error('Image size does not match fixed checkpoint input')
    files=sorted(x for x in source.rglob('*') if x.is_file())
    images=[x for x in files if x.suffix.lower() in SUPPORTED]
    stems=Counter(str(x.relative_to(source).with_suffix('')).lower() for x in images)
    inventory=[]
    for image in images:
        rel=image.relative_to(source)
        record={'image':rel.as_posix(),'sha256':sha(image),'bytes':image.stat().st_size,
                'existing_label':image.with_suffix('.txt').is_file() or (source.parent/'labels'/rel.with_suffix('.txt')).is_file()}
        try:
            with Image.open(image) as im:
                record.update(raw_dimensions=list(im.size),format=im.format,exif=int(im.getexif().get(274,1)))
                im.verify()
        except Exception as exc:record['decode_error']=str(exc)
        inventory.append(record)
    summary={'images_found':len(images),'formats':dict(Counter(x.suffix.lower() for x in images)),
             'images_with_existing_labels':sum(r['existing_label'] for r in inventory),
             'dimension_counts':dict(Counter(str(r.get('raw_dimensions')) for r in inventory)),
             'unsupported_files':[x.relative_to(source).as_posix() for x in files if x.suffix.lower() not in SUPPORTED and x.suffix.lower()!='.txt'],
             'corrupt_images':sum('decode_error' in r for r in inventory)}
    config={'source':str(source),'model':str(model),'model_sha256':sha(model),'class_names':{'0':'odometer_display'},
            'conf':a.conf,'review_conf':a.review_conf,'nms':a.nms,'imgsz':a.imgsz,
            'output_format':'raw_xywh','preprocessing':'analysis.detector.DisplayDetector; BGR, RGB blob, /255, square letterbox 114',
            'coordinate_frame':'OpenCV decoded image (EXIF orientation applied)',
            'detector_code_sha256':sha(ROOT/'analysis/detector.py'),'inventory':inventory,
            'existing_nonimage_hashes':{x.relative_to(source).as_posix():sha(x) for x in files if x not in images}}
    if a.dry_run:
        print(json.dumps({'dry_run':True,'model_metadata':meta,**summary},indent=2));return
    exclusive(output/'config.json',json_bytes(config))
    exclusive(output/'inventory.json',json_bytes(summary))
    detector=DisplayDetector(model,threshold=a.review_conf,input_size=a.imgsz,nms_threshold=a.nms,limit=100)
    results=[]
    for number,(image,entry) in enumerate(zip(images,inventory),1):
        rel=image.relative_to(source)
        record_path=output/'records'/Path(str(rel)+'.json')
        if record_path.exists():
            row=json.loads(record_path.read_text())
            if row['sha256']!=entry['sha256']:raise ValueError('Source changed during resume')
            if row.get('label'):
                label=output/row['label'];valid_label(label)
                if sha(label)!=row['label_sha256']:raise ValueError('Output label changed')
            if row.get('preview') and sha(output/row['preview'])!=row['preview_sha256']:raise ValueError('Output preview changed')
            results.append(row);continue
        row={**entry,'status':'unprocessed','detections':[],'label':None,'reviewer_approved':False}
        try:
            if sha(image)!=entry['sha256']:raise ValueError('Source changed during processing')
            frame=cv2.imread(str(image))
            if frame is None:raise ValueError('OpenCV cannot decode image')
            h,w=frame.shape[:2];row['inference_dimensions']=[w,h]
            start=time.perf_counter();detections=detector.detect(frame)
            row['inference_ms']=(time.perf_counter()-start)*1000
            for d in detections:
                x,y,bw,bh=d['box']
                d.update(class_name='odometer_display',xyxy=[x,y,x+bw,y+bh],
                         yolo=[(x+bw/2)/w,(y+bh/2)/h,bw/w,bh/h])
            row['detections']=detections
            if entry['existing_label']:row['status']='skipped_existing_label'
            elif stems[str(rel.with_suffix('')).lower()]>1:row['status']='review_filename_collision'
            elif not detections:row['status']='no_detection'
            elif len(detections)>1:row['status']='review_multiple'
            elif detections[0]['score']<a.conf:row['status']='review_low_confidence'
            else:
                row['status']='labeled_pending_review'
                lab=Path('labels')/rel.with_suffix('.txt')
                text='0 '+' '.join(f'{v:.10f}' for v in detections[0]['yolo'])+'\n'
                # Validate before committing any output.
                values=detections[0]['yolo']
                if any(not 0<=v<=1 for v in values):raise ValueError('Out-of-bounds output')
                exclusive(output/lab,text.encode());valid_label(output/lab)
                row.update(label=lab.as_posix(),label_sha256=sha(output/lab))
            for d in detections:
                x,y,x2,y2=d['xyxy'];cv2.rectangle(frame,(x,y),(x2,y2),(0,255,0),2)
                cv2.putText(frame,f"0 odometer_display {d['score']:.3f}",(x,max(16,y-6)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
            cv2.putText(frame,row['status'],(8,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
            preview=Path('previews')/Path(str(rel)+'.jpg')
            ok,encoded=cv2.imencode('.jpg',frame)
            if not ok:raise ValueError('Preview encoding failed')
            exclusive(output/preview,encoded.tobytes())
            row.update(preview=preview.as_posix(),preview_sha256=sha(output/preview))
        except Exception as exc:
            row.update(status='error',error=str(exc))
        exclusive(record_path,json_bytes(row));results.append(row)
        if number%50==0:print(f'{number}/{len(images)} processed',flush=True)
    counts=dict(Counter(r['status'] for r in results))
    review=[r for r in results if r['status']!='labeled_pending_review']
    for row in results:
        if sha(source/row['image'])!=row['sha256']:raise ValueError('Original changed: '+row['image'])
        if row.get('label'):
            valid_label(output/row['label'])
            if not (source/row['image']).is_file():raise ValueError('Orphan output label')
    summary.update(status_counts=counts,successfully_labeled=counts.get('labeled_pending_review',0),
                   skipped=counts.get('skipped_existing_label',0),no_detection=counts.get('no_detection',0),
                   flagged_for_review=len(review),label_validation='passed',original_image_hash_validation='passed',
                   model_size_bytes=model.stat().st_size)
    for rel,digest in config['existing_nonimage_hashes'].items():
        if sha(source/rel)!=digest:raise ValueError('Original nonimage file changed: '+rel)
    # Immutable completion files, safe to re-create only when identical.
    exclusive(output/'report.json',json_bytes({'summary':summary,'images':results}))
    exclusive(output/'review.json',json_bytes(review))
    import io
    buf=io.StringIO(newline='');writer=csv.writer(buf)
    writer.writerow(['image','status','class_id','class_name','confidence','xyxy','normalized_xywh','label'])
    for r in results:
        for d in r['detections'] or [{}]:writer.writerow([r['image'],r['status'],d.get('classId'),d.get('class_name'),d.get('score'),json.dumps(d.get('xyxy')),json.dumps(d.get('yolo')),r.get('label')])
    exclusive(output/'report.csv',buf.getvalue().encode())
    samples=[r for r in results if r.get('preview')]
    if samples:
        # Evenly spaced deterministic sample, including flagged images where available.
        chosen=[samples[i] for i in np.linspace(0,len(samples)-1,min(36,len(samples)),dtype=int)]
        sheet=Image.new('RGB',(1200,240*((len(chosen)+3)//4)),'white')
        for i,r in enumerate(chosen):
            with Image.open(output/r['preview']) as im:
                im=im.copy();im.thumbnail((296,210));x=(i%4)*300;y=(i//4)*240
                sheet.paste(im,(x+(300-im.width)//2,y));ImageDraw.Draw(sheet).text((x+4,y+214),r['image'][:40],fill='black')
        buf=io.BytesIO();sheet.save(buf,format='JPEG');exclusive(output/'contact_sheet.jpg',buf.getvalue())
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
