import os,sys,time,json,pathlib,csv,contextlib,io,hashlib,traceback; sys.path.insert(0,str(pathlib.Path.cwd()))
os.environ.setdefault('OCR_VISUAL_SHADOW','0')
import main
from fastapi.testclient import TestClient
base=pathlib.Path('.'); out=pathlib.Path('benchmarks/visual_connectivity_fix_v1/phase_7a'); manifest=list(csv.DictReader((out/'dataset_manifest.csv').open(encoding='utf8')))
client=TestClient(main.app,raise_server_exceptions=False)
for mode in ('0','1'):
 os.environ['OCR_VISUAL_SHADOW']=mode
 target=out/('baseline_results.jsonl' if mode=='0' else 'shadow_results.jsonl')
 done=set()
 if target.exists():
  for line in target.open(encoding='utf8'):
   try:done.add(json.loads(line)['image_id'])
   except:pass
 with target.open('a',encoding='utf8',buffering=1) as sink:
  for ix,row in enumerate(manifest,1):
   iid=int(row['image_id'])
   if iid in done:continue
   path=pathlib.Path(row['path']); start=time.perf_counter(); log=io.StringIO(); err=None; response=None
   try:
    data=path.read_bytes()
    with contextlib.redirect_stdout(log):
     res=client.post('/analyze',files={'file':(path.name,data,'application/octet-stream')})
    response=res.json(); http=res.status_code
   except Exception as e:err=type(e).__name__+': '+str(e);http=None
   elapsed=round(time.perf_counter()-start,4); j=response or {}; odo=(j.get('extractedData')or{}).get('odometer') or {}
   rowout={'image_id':iid,'path':row['path'],'mode':mode,'sha256':row['sha256'],'http_status':http,'reading':odo.get('value'),'raw_candidate':None,'confidence':odo.get('confidence'),'ocr_confidence':odo.get('ocrConfidence'),'level':odo.get('level'),'decimal_status':odo.get('decimalStatus'),'review':odo.get('requiresReview'),'redo':j.get('redoRequired'),'status':j.get('status'),'pass':j.get('passUsed'),'processing_time_api':j.get('processingTimeSec'),'wall_seconds':elapsed,'detected':j.get('allDetectedData'),'semantic_response':j,'visual_log':log.getvalue() if mode=='1' else None,'exception':err}
   sink.write(json.dumps(rowout,ensure_ascii=True)+'\n')
   if iid%10==0: print(f'mode={mode} completed={iid}/{len(manifest)} elapsed={elapsed:.2f}s',flush=True)
print('benchmark passes complete',flush=True)
