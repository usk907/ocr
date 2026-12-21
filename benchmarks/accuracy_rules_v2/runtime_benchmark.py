import os,sys,json,csv,hashlib,time,io,asyncio,contextlib,ctypes,statistics
from pathlib import Path
from starlette.datastructures import UploadFile
ROOT=Path(r'C:\Users\kusha\ocr');sys.path.insert(0,str(ROOT));OUT=Path(__file__).parent/'ocr_results';OUT.mkdir(exist_ok=True)
for key in ('OCR_VISUAL_SHADOW','OCR_VISUAL_ADAPTIVE','OCR_EXPERIMENTAL_RANKING','OCR_ADDITIONAL_RECOVERY','OCR_ADDITIONAL_RECOVERY_SHADOW'):os.environ[key]='0'
mode=sys.argv[1];import main
manifest=json.loads((ROOT/'benchmarks/targeted_accuracy_improvement/manifest.json').read_text());targets={'od51.jpg','od1.jpg','od13.jpg','od22.jpg','od39.jpg','od70.jpg','od7.webp','ODO V 14.jpg','ODO V 33.jpg','ODO V 37.jpg','ODO V 47.jpg','ODO VIK 039.jpg','ODO VIK 047.jpg','odo_0139.jpg','odo_0309.jpg','odo_0166.jpg','odo_0168.jpg','odo_0171.jpg','odo_0217.jpg','odo_0275.jpg','odo_0674.jpg'}
fail=[r for r in manifest if r['group']=='failed51'];others=[r for r in manifest if r['group']!='failed51'];chosen=[];seen=set()
for r in sorted(manifest,key=lambda r:Path(r['path']).name not in targets):
 if Path(r['path']).name in targets and r['sha256'] not in seen:chosen.append(r);seen.add(r['sha256'])
for r in fail+others:
 if r['sha256'] not in seen:chosen.append(r);seen.add(r['sha256'])
# Complete saved failure cohort plus ten previously correct regression images.
chosen=[r for r in chosen if r['group']=='failed51' or Path(r['path']).name in targets]+[r for r in others if r['sha256'] not in {x['sha256'] for x in chosen if x['group']=='failed51' or Path(x['path']).name in targets}][:10]
(OUT/'selection.json').write_text(json.dumps([{k:r.get(k) for k in ('path','sha256','group','expected')} for r in chosen],indent=2))
with (OUT/(mode+'.jsonl')).open('w',encoding='utf-8',buffering=1) as stream:
 for i,r in enumerate(chosen):
  p=ROOT/r['path'];data=p.read_bytes();assert hashlib.sha256(data).hexdigest()==r['sha256'];log=io.StringIO();start=time.perf_counter()
  try:
   with contextlib.redirect_stdout(log):response=asyncio.run(main.analyze_image(file=UploadFile(file=io.BytesIO(data),filename=p.name),url=None,image_url=None,doc_type='odometer'))
   row={'file':p.name,'sha256':r['sha256'],'group':r['group'],'expected':r.get('expected'),'response':response,'seconds':time.perf_counter()-start,'log':log.getvalue()}
  except Exception as e:row={'file':p.name,'error':repr(e),'seconds':time.perf_counter()-start}
  stream.write(json.dumps(row,default=str)+'\n');print(mode,i+1,len(chosen),p.name,round(row['seconds'],2),flush=True)
