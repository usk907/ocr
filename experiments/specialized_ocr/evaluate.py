"""Isolated CPU evaluation on saved windows. Expected labels never enter inference."""
import argparse, ast, csv, hashlib, json, os, sys, time, contextlib, io
from pathlib import Path
os.environ["OMP_NUM_THREADS"]="2"
sys.path.insert(0,str(Path.cwd()))
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from analysis.adaptive_reconstruction import _layout, SOURCE_HASH, adaptive_verification
from analysis.digit_segmentation import segment_digits
from analysis.visual_verification import verify_digit

ROOT=Path(__file__).resolve().parent
OUT=Path('benchmarks/visual_connectivity_fix_v1/phase_7a_3b')
PREV=OUT.parent/'phase_7a_3'
def write_csv(name,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with (OUT/name).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fields or ['status']);w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()})
def rows(path):return list(csv.DictReader(path.open(encoding='utf8')))
def peak():
 import ctypes
 from ctypes import wintypes
 class Mem(ctypes.Structure):
  _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(k,ctypes.c_size_t) for k in ['peak','working','q1','q2','q3','q4','p1','p2']]
 m=Mem();m.cb=ctypes.sizeof(m)
 k=ctypes.WinDLL('kernel32');k.GetCurrentProcess.restype=wintypes.HANDLE
 fn=ctypes.WinDLL('psapi').GetProcessMemoryInfo
 fn.argtypes=[wintypes.HANDLE,ctypes.POINTER(Mem),wintypes.DWORD]
 return m.peak if fn(k.GetCurrentProcess(),ctypes.byref(m),m.cb) else None
def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 manifest=rows(PREV/'remaining_failure_manifest.csv')
 recovered=rows(PREV/'recovered_regression_manifest.csv')
 manifest += [r for r in recovered if Path(r['path']).name=='od51.jpg']
 compared={r['source_sha256']:r for r in rows(PREV/'targeted_results_comparison.csv')}
 review=(PREV/'debug_images/review_paths.txt').read_text().splitlines()
 records=[]
 for r in manifest:
  name=Path(r['path']).stem.replace(' ','_'); fam=r['display_family'].lower()
  family='digital' if 'digital' in fam else 'mechanical' if 'mechanical' in fam else 'unknown'
  # Visual review of the saved Phase 7A.3 crop contact sheets.
  digital_review={'odo_0166','odo_0217','odo_0285','odo_0673','odo_0674','odo_0681'}
  mechanical_review={'odo_0056','odo_0065','odo_0105','odo_0106','odo_0139','odo_0160',
                     'odo_0273','odo_0309','odo_0368','odo_0446','odo_0453','odo_0462',
                     'odo_0503','odo_0504','odo_0536','odo_0557','odo_0706','odo_0707',
                     'odo_0722','odo_0763','odo_0764','odo_0159'}
  if name in digital_review:family='digital'
  if name in mechanical_review:family='mechanical'
  windows=[p for p in map(Path,review) if p.parent.parent.name=='final_'+name]
  current=compared[r['sha256']]['current_value']
  count=len(current.replace('.','')) if current else None
  windows.sort(key=lambda p:p.parent.name!=compared[r['sha256']].get('selected_trial',''))
  status='available_saved_window' if windows else 'no_saved_localization'
  category=('digital decimal' if '.' in r['expected_reading'] else 'digital integer') if family=='digital' else ('mechanical fractional' if '.' in r['expected_reading'] else 'mechanical integer')
  if not windows:category='localization failures'
  if name=='odo_0764':category+='; transitioning mechanical wheels'
  if 'partially' in r['readability'].lower():category+='; ambiguous'
  records.append(dict(r,family=family,category=category,windows=[str(p) for p in windows[:2]],ocr_count=count,
                      rapid=current,status=status,false_acceptance=compared[r['sha256']]['stage']=='false_acceptance'))
 (OUT/'evaluation_manifest.json').write_text(json.dumps(records,indent=2))
 write_csv('targeted_dataset.csv',[{k:v for k,v in r.items() if k in ['path','sha256','family','category','windows','ocr_count','rapid','status','false_acceptance','label_verification_status']} for r in records])
 return records
def wheel_tensor(crop,width):
 gray=crop.min(2) if crop.ndim==3 else crop
 image=Image.fromarray(gray).resize((width,48),Image.Resampling.BILINEAR)
 return np.asarray(ImageOps.autocontrast(image,cutoff=1),np.float32)[None]/255
def evaluate(model):
 records=json.loads((OUT/'evaluation_manifest.json').read_text())
 start=time.perf_counter(); sessions=None
 if model.startswith('wheels'):
  options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
  sessions=ort.InferenceSession(str(ROOT/(model+'.onnx')),sess_options=options,providers=['CPUExecutionProvider'])
 elif model=='lcd':
  import torch
  torch.set_num_threads(2);torch.set_num_interop_threads(1)
  # Parse and compile only the inspected network class, never repository top-level code.
  tree=ast.parse((ROOT/'research/lcd-digit-recognition_ocr_reader.py').read_text())
  cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CRNN')
  ns={'nn':torch.nn}
  exec(compile(ast.Module(body=[cls],type_ignores=[]),'inspected_CRNN','exec'),ns)
  sessions=ns['CRNN'](12)
  sessions.load_state_dict(torch.load(ROOT/'final_crnn.pth',map_location='cpu',weights_only=True));sessions.eval()
 else:
  options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
  sessions=ort.InferenceSession(str(ROOT/'openocr_rec_model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
 init=time.perf_counter()-start; initialization_peak=peak()
 outputs=[];digit_results=[]; latency=[]
 for r in records:
  if model.startswith('wheels') and r['family']!='mechanical':continue
  if model=='lcd' and r['family']!='digital':continue
  for window in r['windows']:
   image=cv2.imread(window)
   n=r['ocr_count']
   # Count uses saved OCR hypotheses. Blank responses cannot supply an identity or count.
   if not n or not 3<=n<=7:continue
   start=time.perf_counter()
   if model.startswith('wheels'):
    with contextlib.redirect_stdout(io.StringIO()):cells,panel=_layout(image,n)
    if not cells:continue
    _,top,_,bottom=panel
    inputs={'cells':np.array([wheel_tensor(image[top:bottom,l:rr],32) for l,rr,_ in cells])}
    if len(sessions.get_inputs())>1:
     context=[]
     for l,rr,_ in cells:
      half=(rr-l)//2; a,b=l-half,rr+half
      padded=cv2.copyMakeBorder(image[top:bottom,max(0,a):min(image.shape[1],b)],0,0,max(0,-a),max(0,b-image.shape[1]),cv2.BORDER_REPLICATE)
      context.append(wheel_tensor(padded,64))
     inputs['context']=np.array(context)
    t=time.perf_counter();logits=sessions.run(None,inputs)[0];infer=time.perf_counter()-t
    exp=np.exp(logits-logits.max(1,keepdims=True));probs=exp/exp.sum(1,keepdims=True)
    positions=np.argmax(probs,1)/10
    # Round to nearest digit for readable static wheels; retain all raw positions.
    pred=''.join(str(int(np.floor(v+.5))%10) for v in positions)
    for i,v in enumerate(positions):
     digit_results.append({'model':model,'path':r['path'],'window':window,'index':i,'position':float(v),'prediction':pred[i],
                           'raw_peak':float(probs[i].max()),'reference_proxy':r['expected_reading'].replace('.','')[i] if len(r['expected_reading'].replace('.',''))==n else '',
                           'label_status':r['label_verification_status'],'rapid_sequence':r['rapid']})
   elif model=='lcd':
    rgb=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)).resize((256,64),Image.Resampling.BILINEAR)
    import torch
    x=torch.from_numpy((np.asarray(rgb).astype('float32')/127.5-1).transpose(2,0,1).copy())[None]
    t=time.perf_counter()
    with torch.inference_mode():logits=sessions(x)[:,0].numpy()
    infer=time.perf_counter()-t
    ids=logits.argmax(1);pred='';prev=-1
    for i in ids:
     if i!=11 and i!=prev:pred+='0123456789.'[i]
     prev=i
   else:
    meta=sessions.get_inputs()[0];h=meta.shape[2] if isinstance(meta.shape[2],int) else 48
    w=meta.shape[3] if isinstance(meta.shape[3],int) else max(320,int(np.ceil(h*image.shape[1]/image.shape[0])))
    used=min(w,int(np.ceil(h*image.shape[1]/image.shape[0])))
    x=np.zeros((1,3,h,w),np.float32);x[0,:,:,:used]=(cv2.resize(image,(used,h)).astype('float32')/127.5-1).transpose(2,0,1)
    t=time.perf_counter();logits=sessions.run(None,{meta.name:x})[0];infer=time.perf_counter()-t
    chars=['blank']+(ROOT/'openocr_dict.txt').read_text(encoding='utf8').splitlines()+[' ']
    if logits.shape[-1]!=len(chars):raise ValueError(f'dictionary mismatch {logits.shape} vs {len(chars)}')
    ids=logits[0].argmax(1);pred='';prev=-1
    for i in ids:
     if i and i!=prev:pred+=chars[i]
     prev=i
   elapsed=time.perf_counter()-start;latency.append(infer)
   outputs.append({'model':model,'path':r['path'],'window':window,'kind':'saved_automatic_window',
                   'prediction':pred,'reference':r['expected_reading'],'reference_status':r['label_verification_status'],
                   'raw_digit_proxy_match':pred==r['expected_reading'].replace('.',''),
                   'rapid_sequence':r['rapid'],'inference_ms':infer*1000,'complete_display_ms':elapsed*1000})
 (OUT/(model+'_results.json')).write_text(json.dumps({'results':outputs,'digits':digit_results,
   'performance':{'model':model,'init_seconds':init,'inference_ms_mean':np.mean(latency)*1000 if latency else None,
   'inference_ms_max':max(latency)*1000 if latency else None,'init_peak_bytes':initialization_peak,
   'peak_bytes':peak(),'windows':len(outputs),'threads':2}},indent=2),encoding='utf8')
 print(model,len(outputs),flush=True)
if __name__=='__main__':
 arg=sys.argv[1]
 if arg=='prepare':prepare()
 else:evaluate(arg)

