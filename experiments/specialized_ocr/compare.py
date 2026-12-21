import sys,json,copy,contextlib,io,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate as e
import cv2,numpy as np
out=e.OUT
records=json.loads((out/'evaluation_manifest.json').read_text())
# Operator boxes come from the already recorded Phase 7A.3 visual review.
probes=json.loads((e.PREV/'real_digital_crop_probes.json').read_text())
manual=out/'manual_digital';manual.mkdir(exist_ok=True)
selected=[]
for probe in probes:
 record=copy.deepcopy(next(r for r in records if Path(r['path']).name==probe['image']))
 im=cv2.imread(probe['source_window']);a,b,c,d=probe['operator_crop_pixels'];crop=im[b:d,a:c]
 file=manual/probe['image'];cv2.imwrite(str(file),crop)
 record['windows']=[str(file)];record['ocr_count']=len(probe['crop_only_visual_reference'])
 record['expected_reading']=probe['crop_only_visual_reference']
 record['label_verification_status']='manual visual crop transcription; substring only for odo_0217'
 selected.append(record)
(manual/'evaluation_manifest.json').write_text(json.dumps(selected))
e.OUT=manual
for model in ('lcd','openocr'):e.evaluate(model)
e.OUT=out
# Compare every available wheel cell to the existing visual methods.
results=[];hybrids=[]
for r in records:
 if r['family']!='mechanical' or not r['ocr_count'] or not 3<=r['ocr_count']<=7:continue
 for window in r['windows']:
  im=cv2.imread(window);n=r['ocr_count']
  token=e.SOURCE_HASH.set(r['sha256'])
  try:
   with contextlib.redirect_stdout(io.StringIO()):
    adaptive=e.adaptive_verification(im,'0'*n)
    seg=e.segment_digits(im,n)
    _,panel=e._layout(im,n)
  finally:e.SOURCE_HASH.reset(token)
  for i in range(n):
   with contextlib.redirect_stdout(io.StringIO()):
    syn=e.verify_digit(seg['cells'][i],'0','mechanical') if seg else None
   ar=adaptive.get('cells',[{}]*n)[i]
   predictions={}
   for model in ('wheels-v1','wheels-v2','wheels-v3'):
    saved=json.loads((out/(model+'_results.json')).read_text())
    item=next((d for d in saved['digits'] if d['window']==window and d['index']==i),{})
    predictions[model]=item
   ref=r['expected_reading'].replace('.','')
   actual=ref[i] if len(ref)==n else ''
   rapid=r['rapid'].replace('.','')
   results.append({'path':r['path'],'window':window,'index':i,'rapid_digit':rapid[i] if len(rapid)==n else '',
    'synthetic_digit':syn.get('visualDigit') if syn else None,
    'synthetic_reliable':syn.get('reliable') if syn else None,
    'adaptive_digit':ar.get('visualDigit'),'adaptive_reliable':ar.get('reliable'),
    'reference_proxy':actual,'label_status':r['label_verification_status'],
    **{model:d.get('prediction') for model,d in predictions.items()},
    **{model+'_position':d.get('position') for model,d in predictions.items()}})
   d=predictions['wheels-v3']
   # Conservative offline combination abstains unless adaptive provides a reliable match.
   agreed=ar.get('reliable') and d.get('prediction')==ar.get('visualDigit')
   hybrids.append({'path':r['path'],'window':window,'index':i,'wheel_prediction':d.get('prediction'),
                    'adaptive_prediction':ar.get('visualDigit'),'adaptive_reliable':ar.get('reliable'),
                    'hybrid_digit':d.get('prediction') if agreed else '', 'abstains':not agreed,
                    'reference_proxy':actual,'proxy_agreement':d.get('prediction')==actual if agreed and actual else None})
e.write_csv('per_digit_comparison.csv',results);e.write_csv('hybrid_experiment_results.csv',hybrids)
e.write_csv('manual_digital_recognition_results.csv',[dict(r,kind='manual_crop_diagnostic') for f in manual.glob('*_results.json') for r in json.loads(f.read_text())['results']])
print('comparison cells',len(results))

