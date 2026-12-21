"""Isolated local benchmark CLI. Never imports production main.py."""
import argparse, contextlib, csv, hashlib, json, os, re, socket, sys, time
from pathlib import Path
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
# Byte-identical modules retain their original absolute imports. Fail on namespace
# collisions instead of accidentally importing the production checkout.
for name in ('analysis','parsers','analog_deskew'):
    if name in sys.modules: raise RuntimeError('Use a fresh runner process: legacy namespace already loaded')
sys.path.insert(0,str(HERE/'legacy'))
from local_helpers import (decode_and_resize,detect_lighting,enhance_adaptive,
    _normalize_extracted_fields,_build_extraction_status)
from analysis.pipeline import DashboardAnalyzer
from analysis.reliability import read_dashboard,rectify_candidate
from analysis.odometer_localization import rotation_matrix,inverse_transform_points
from analysis.additional_recovery.display_type import classify_odometer_display
from adapters import RapidAdapter,YOLOAdapter,OpenOCRCTCAdapter
from geometry_trace import GeometryTrace
from manifest import preflight

@contextlib.contextmanager
def offline():
    def deny(*a,**k):raise RuntimeError('Network disabled by experimental benchmark; local artifacts only')
    old=(socket.socket.connect,socket.create_connection)
    socket.socket.connect=deny;socket.create_connection=deny
    try:yield
    finally:socket.socket.connect,socket.create_connection=old

class HybridEngine:
    """Retain RapidOCR full-frame semantic context; add YOLO region hypotheses.

    YOLO confidence never becomes recognition confidence. The existing analyzer
    handles cardinal/fine-angle passes, grouping, agreement and final rejection.
    """
    def __init__(self,rapid,detector=None,recognizer=None):
        self.rapid,self.detector,self.recognizer=rapid,detector,recognizer
        self.events=[]
        self.recognition_inputs=[]
    def recognize_crops(self,crops):
        path='rapidocr_crop_recognition'
        if self.recognizer is not None:
            try:
                r=self.recognizer.recognize(crops)
                if len(r.txts)!=len(crops):raise ValueError('Recognizer changed batch cardinality')
                # Fall back individually for empty reads; preserve successful peers.
                texts=list(r.txts);scores=list(r.scores)
                for i,text in enumerate(texts):
                    if not text.strip():
                        fallback=self.rapid.recognize([crops[i]])
                        texts[i],scores[i]=fallback.txts[0],fallback.scores[0]
                        self.events.append({'path':'openocr_empty_crop_to_rapidocr','index':i})
                from types import SimpleNamespace
                r=SimpleNamespace(txts=texts,scores=scores);path='openocr_crop_recognition'
            except Exception as exc:
                self.events.append({'path':'openocr_crop_error_to_rapidocr','error':str(exc)})
                r=self.rapid.recognize(crops);path='rapidocr_crop_fallback'
        else:r=self.rapid.recognize(crops)
        for crop,text,confidence in zip(crops,r.txts,r.scores):
            saved=crop.copy()
            if hasattr(self,'geometry') and self.geometry.get(crop) is not None:self.geometry.put(saved,self.geometry.get(crop))
            self.recognition_inputs.append((saved,str(text),float(confidence),path))
        self.events.append({'path':path,'images':len(crops)})
        self.last_recognition_path=path
        return r
    def recognize(self,image):
        context=self.rapid.detect_recognize(image)
        self.events.append({'path':'rapidocr_full_frame_context','detections':len(context)})
        if self.detector is None:return context
        try:regions=self.detector.detect(image)
        except Exception as exc:
            self.events.append({'path':'yolo_failure_to_rapidocr','error':str(exc)});return context
        added=[]
        for region in regions[:2]:
            x,y,w,h=region['box']; px,py=round(w*.12),round(h*.25)
            l,t=max(0,x-px),max(0,y-py);r,b=min(image.shape[1],x+w+px),min(image.shape[0],y+h+py)
            crop=image[t:b,l:r]
            if not crop.size:continue
            # Existing RapidOCR polygons retain text geometry and nearby labels.
            localized=self.rapid.detect_recognize(crop)
            if not localized:
                localized=[{'text':'','confidence':0.,'box':[[0,0],[r-l-1,0],[r-l-1,b-t-1],[0,b-t-1]]}]
            for d in localized:
                q=np.asarray(d['box'],np.float32)
                rec_crop=rectify_candidate(crop,{'box':q.tolist()})
                path='yolo_rapidocr';text,confidence=d['text'],d['confidence']
                if self.recognizer is not None and rec_crop is not None:
                    try:
                        result=self.recognize_crops([rec_crop])
                        if result.txts and result.txts[0].strip():text,confidence=result.txts[0],float(result.scores[0]);path='yolo_'+self.last_recognition_path
                        else:path='openocr_empty_to_rapidocr'
                    except Exception as exc:
                        path='openocr_error_to_rapidocr';self.events.append({'path':path,'error':str(exc)})
                elif self.recognizer is None and rec_crop is not None:
                    result=self.recognize_crops([rec_crop])
                    if result.txts and result.txts[0].strip():text,confidence=result.txts[0],float(result.scores[0])
                if not text:continue
                added.append({'text':text,'confidence':round(float(confidence),3),'box':(q+[l,t]).tolist()})
                self.events.append({'path':path,'detector_score':region['score'],'frame_box':[l,t,r-l,b-t],
                                    'text':text,'recognition_confidence':float(confidence)})
        # One observation per same text/polygon per pass; no double credit for
        # identical full-frame + crop predictions.
        from analysis.pipeline import DashboardAnalyzer
        for d in added:
            overlap=[i for i,c in enumerate(context) if DashboardAnalyzer.spatial_overlap(d['box'],c['box'])>=.5]
            # OpenOCR is the primary reading in overlapping YOLO regions in mode3.
            if self.recognizer is not None:
                from analysis.dashboard import LABEL
                labels=[]
                for i in overlap:
                    c=context[i]
                    if LABEL.search(c['text']):
                        label_text=re.sub(r'\d[\d,.]*','',c['text']).strip()
                        labels.append(dict(c,text=label_text))
                context=[c for i,c in enumerate(context) if i not in overlap]
                context.extend(labels)
            elif any(context[i]['text']==d['text'] for i in overlap):continue
            context.append(d)
        if not regions:self.events.append({'path':'no_yolo_detection_to_rapidocr'})
        return context

class Trace:
    """Capture local variables without editing source algorithms or thresholds."""
    def __init__(self,geometry):self.frames={};self.best=None;self.crop=None;self.crop_meta=None;self.geometry=geometry;self.ranks={}
    def __call__(self,frame,event,arg):
        if event!='return':return
        f=frame.f_code.co_name;v=frame.f_locals
        if f=='score' and 't' in v and hasattr(v['t'],'support_group') and isinstance(arg,tuple):self.ranks[id(v['t'])]=arg
        if f=='record_meta' and 'variant' in v:
            source=v['variant'];self.frames[v['name']]=source
        if f=='add' and 'processed' in v:
            source=v['raw'] if v['processed'] is None else v['processed']
            if self.geometry.get(source) is None and source.shape==v['raw'].shape and self.geometry.get(v['raw']) is not None:self.geometry.put(source,self.geometry.get(v['raw']))
            self.frames[v['name']]=source
        if f=='read_dashboard':self.best=v.get('best');self.crop_meta=v.get('crop_diagnostics')
        if f=='read_cropped_odometer' and arg is not None:self.crop=v.get('main')

def safe(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    return value

def panel(images,labels,path):
    tiles=[]
    for image,label in zip(images,labels):
        canvas=np.full((340,480,3),245,np.uint8)
        cv2.putText(canvas,label,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
        if image is not None and image.size:
            scale=min(460/image.shape[1],300/image.shape[0]);im=cv2.resize(image,None,fx=scale,fy=scale)
            canvas[36:36+im.shape[0],10:10+im.shape[1]]=im
        else:cv2.putText(canvas,'Unavailable: see trace',(15,170),0,.5,(0,0,100),1)
        tiles.append(canvas)
    if not cv2.imwrite(str(path),np.concatenate(tiles,axis=1)):raise IOError(path)

def _evaluate_one(path,out,mode,policy,rapid,detector,recognizer,geometry):
    start=time.perf_counter();data=path.read_bytes();before=hashlib.sha256(data).hexdigest()
    original=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if original is None:raise ValueError('Invalid image')
    native=[];image=decode_and_resize(data,max_width=960 if policy=='legacy' else 4096,source=native)
    lighting=detect_lighting(image);engine=HybridEngine(rapid,detector,recognizer);engine.geometry=geometry;trace=Trace(geometry)
    old=sys.getprofile();sys.setprofile(trace)
    try:
        if policy=='legacy':
            detections,fields,pass_name=read_dashboard(image,engine.recognize,enhance_adaptive,lighting,engine.recognize_crops,native[0] if native else None)
            clipped=bool(fields.pop('_clipped',False));_normalize_extracted_fields(fields)
            status=_build_extraction_status('odometer',fields,clipped)
            candidate=dict(fields.get('odometer') or {})
            reading=None if status['redoRequired'] else candidate.get('value')
            reasons=[status['message']] if status['redoRequired'] else []
            best=trace.best;pick=best.pick if best is not None else {};confidence=candidate.get('confidence')
            orientation=best.orientation if best else None
            corrected=trace.frames.get(pass_name);quad=None;geometry_note=None
            if best is not None and best.family in ('full','adaptive') and pick.get('box'):
                corrected=trace.frames.get(best.name)
                matrix,_=rotation_matrix(image.shape[1],image.shape[0],orientation)
                quad=inverse_transform_points(pick['box'],matrix)
            else:geometry_note='Winner crop/deskew source mapping unavailable from retained legacy metadata; not guessed'
            crop=trace.crop
            if crop is None and corrected is not None and pick.get('box'):
                crop=rectify_candidate(corrected,pick)
            score=trace.ranks.get(id(best),(None,))[0] if best and best.value is not None else None
            raw_text=pick.get('raw');raw_conf=candidate.get('ocrConfidence');result={'fields':fields,'status':status,'passUsed':pass_name}
            orientation_evidence=[]
        else:
            result=DashboardAnalyzer(engine,enhance_adaptive,detector).analyze(image)
            extracted=result.get('extractedData') or {};candidate=extracted.get('odometer') or {}
            reading=candidate.get('value');reasons=result.get('reasons',[]) if reading is None else []
            candidates=[c for c in result.get('candidateParameters',[]) if c.get('field')=='odometer']
            chosen=next((c for c in candidates if reading is not None and c.get('value')==reading),None)
            if chosen is None:chosen=max(candidates,key=lambda c:c.get('confidence',0),default={})
            raws=result.get('rawOcr',[]);observations=[raws[i] for i in chosen.get('rawIndices',[])];representative=next(iter(observations),{})
            pass_name=representative.get('sourcePass');orientation=representative.get('orientation')
            quad=representative.get('originalBox');corrected=trace.frames.get(pass_name);geometry_note=None
            crop=None
            if corrected is not None and representative.get('box'):crop=rectify_candidate(corrected,representative)
            confidence=chosen.get('confidence');score=confidence;raw_text=representative.get('text');raw_conf=representative.get('confidence')
            orientation_evidence=[{'orientation':o['orientation'],'pass':o['sourcePass']} for o in observations]
            if not representative:geometry_note='No semantic odometer candidate; no region selected'
        mapped_direct=False
        if policy=='legacy' and trace.best is not None:
            candidate_frame=corrected
            if candidate_frame is None:
                # Region trials retain raw crop dimensions in their provenance.
                dims=(trace.best.provenance or {}).get('image_dimensions') or {}
                exact=[frame for frame,text,conf,_ in engine.recognition_inputs
                       if text==str(raw_text) and frame.shape[:2]==(dims.get('height'),dims.get('width'))
                       and geometry.get(frame) is not None]
                candidate_frame=next(iter(exact),None)
            if candidate_frame is not None and trace.best.pick.get('box'):
                direct=geometry.points(candidate_frame,trace.best.pick['box'])
                if direct is not None:
                    quad=direct;mapped_direct=True;geometry_note=None
                    if corrected is None:corrected=candidate_frame
        if quad is not None and not mapped_direct:
            quad=np.asarray(quad,np.float64)
            # Match the legacy pipeline's half-pixel resize mapping.
            quad[:,0]=(quad[:,0]+.5)*original.shape[1]/image.shape[1]-.5
            quad[:,1]=(quad[:,1]+.5)*original.shape[0]/image.shape[0]-.5
        overlay=original.copy()
        if quad is not None:cv2.polylines(overlay,[np.rint(quad).astype(np.int32)],True,(0,255,0),2)
        classification='UNKNOWN'
        if quad is not None and raw_text:
            classification=classify_odometer_display(original,[{'text':str(raw_text),
                'confidence':float(raw_conf or 0),'box':safe(quad)}],{'odometer':candidate}).value
        # The copied classifier examines the candidate window, not the whole dial.
        fine=None
        if pass_name and 'analog_deskew_' in pass_name:
            try:fine=float(pass_name.rsplit('analog_deskew_',1)[1].replace('deg',''))
            except ValueError:pass
        target=out/before[:16];target.mkdir(exist_ok=True)
        if reading is None and not reasons:reasons=['no_accepted_odometer']
        inference_artifacts=[]
        for i,(frame,text,conf,path_used) in enumerate(engine.recognition_inputs):
            artifact=target/f'inference_crop_{i:03d}.png'
            cv2.imwrite(str(artifact),frame)
            inference_artifacts.append({'path':str(artifact),'text':text,'confidence':conf,'model_path':path_used})
        matching=[(frame,text,conf) for frame,text,conf,_ in engine.recognition_inputs
                  if text==str(raw_text) and (raw_conf is None or abs(conf-raw_conf)<.002)]
        crop_exact=bool(matching)
        if matching:crop=matching[0][0]
        if corrected is not None:cv2.imwrite(str(target/'corrected.png'),corrected)
        if crop is not None:cv2.imwrite(str(target/'ocr_crop.png'),crop)
        cv2.imwrite(str(target/'region.png'),overlay)
        panel([original,corrected,overlay,crop],['Original','Evidence corrected frame','Source odometer region','Diagnostic rectified crop'],target/'diagnostic.jpg')
        record={'image':str(path),'image_sha256':before,'mode':mode,'baseline_policy':policy,'selected_orientation':orientation,
            'orientation_note':'Representative evidence pass; validation may aggregate several orientations',
            'orientation_evidence':orientation_evidence,'fine_rotation_angle_degrees':fine,
            'detected_odometer_region':safe(quad),'source_coordinate_quad':safe(quad),'geometry_note':geometry_note,
            'rectified_crop':str(target/'ocr_crop.png') if crop is not None else None,
            'crop_note':'Representative matching actual recognition input' if crop_exact else 'Diagnostic rerender from evidence polygon; full-frame RapidOCR internal crops are not exposed',
            'recognition_input_artifacts':inference_artifacts,
            'original_image':str(path),'corrected_image':str(target/'corrected.png') if corrected is not None else None,
            'diagnostic':str(target/'diagnostic.jpg'),'raw_recognized_text':raw_text,'recognition_confidence':raw_conf,
            'candidate_score':score,'final_confidence':confidence,'selected_reading':reading,'rejection_reason':reasons,
            'candidate_score_kind':'legacy_trial_ranking' if policy=='legacy' else 'v2_evidence_confidence',
            'display_classification':classification,'processing_time_sec':time.perf_counter()-start,
            'model_and_fallback_path':engine.events,'pass_used':pass_name,'internal_result':safe(result)}
    finally:sys.setprofile(old)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=before:raise RuntimeError('Input changed during evaluation')
    return record

def evaluate_one(path,out,mode,policy,rapid,detector,recognizer):
    with GeometryTrace() as geometry:
        return _evaluate_one(path,out,mode,policy,rapid,detector,recognizer,geometry)

def evaluate(config):
    root=Path(config['dataset_root']).expanduser().resolve();manifest=Path(config['manifest']).expanduser().resolve()
    expected=878 if config.get('full_dataset') else 20
    if config.get('full_dataset') and not config.get('authorize_full_878'):raise ValueError('Full 878 evaluation requires authorize_full_878=true')
    identity=preflight(root,manifest,expected)
    for key in ('manifest_sha256','ordered_dataset_sha256'):
        if config.get('expected_'+key) and config['expected_'+key]!=identity[key]:raise ValueError(f'Cross-mode dataset identity mismatch: {key}')
    paths=[Path(r['absolute_path']) for r in identity['images']]
    out=Path(config['output']).expanduser().resolve()
    if out==root or out.is_relative_to(root):raise ValueError('Output must be outside original dataset')
    out.mkdir(parents=True,exist_ok=False)
    (out/'dataset_identity.json').write_text(json.dumps(identity,indent=2))
    mode=config['mode'];policy=config.get('pipeline_policy',config.get('baseline_policy','legacy'))
    if policy not in ('legacy','v2'):raise ValueError('pipeline_policy must be legacy or v2')
    if mode not in ('rapidocr_baseline','yolo_rapidocr','yolo_openocr'):raise ValueError('Unknown mode')
    # Optional research features need omitted private assets and explicit integration.
    for k in list(os.environ):
        if k.startswith('OCR_'):os.environ.pop(k)
    os.environ['YOLO_CONFIG_DIR']=str(out/'ultralytics_settings')
    with offline():
        rapid=RapidAdapter(**config['rapidocr']);detector=YOLOAdapter(**config['yolo']) if mode!='rapidocr_baseline' else None
        recognizer=OpenOCRCTCAdapter(**config['openocr']) if mode=='yolo_openocr' else None
        records=[]
        for index,p in enumerate(paths):
            if hashlib.sha256(p.read_bytes()).hexdigest()!=identity['images'][index]['sha256']:
                raise RuntimeError(f'Input changed since preflight: {p.name}')
            image_start=time.perf_counter()
            try:record=evaluate_one(p,out,mode,policy,rapid,detector,recognizer)
            except Exception as exc:
                record={k:None for k in ('selected_orientation','fine_rotation_angle_degrees','detected_odometer_region',
                    'source_coordinate_quad','rectified_crop','raw_recognized_text','recognition_confidence','candidate_score',
                    'final_confidence','selected_reading','diagnostic')}
                record.update(image=str(p),original_image=str(p),mode=mode,baseline_policy=policy,
                    image_sha256=identity['images'][index]['sha256'],rejection_reason=['execution_error'],
                    display_classification='UNKNOWN',processing_time_sec=time.perf_counter()-image_start,
                    model_and_fallback_path=[],error=f'{type(exc).__name__}: {exc}')
            records.append(record)
            record.update(manifest_index=index,dataset_relative_path=identity['images'][index]['relative_path'],
                          preflight_image_sha256=identity['images'][index]['sha256'])
            with (out/'results.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(safe(record))+'\n')
        summary={'images':len(records),'accepted_readings':sum(r.get('selected_reading') is not None for r in records),
                 'errors':sum('error' in r for r in records),'accuracy':'Unknown without ground truth'}
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
        fields=['image','mode','baseline_policy','selected_orientation','fine_rotation_angle_degrees','raw_recognized_text',
                'recognition_confidence','candidate_score','final_confidence','selected_reading','rejection_reason','display_classification','processing_time_sec','diagnostic']
        with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:safe(r.get(k)) for k in fields} for r in records)
        (out/'run_config.json').write_text(json.dumps(config,indent=2))
        model_hashes={}
        for group in ('rapidocr','yolo','openocr'):
            for key,value in config.get(group,{}).items():
                if (key.endswith('_path') or key in ('path','dictionary')) and isinstance(value,str) and Path(value).is_file():
                    model_hashes[group+'.'+key]=hashlib.sha256(Path(value).read_bytes()).hexdigest()
        (out/'model_hashes.json').write_text(json.dumps(model_hashes,indent=2))
        print(json.dumps(summary))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args()
    evaluate(json.loads(Path(args.config).read_text(encoding='utf-8')))
