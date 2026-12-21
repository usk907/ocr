"""Bounded urgent validation using existing labels and saved baseline responses."""
import os,sys,csv,json,time,io,contextlib
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import main
import analysis.reliability as reliability
from fastapi.testclient import TestClient
BASE=Path('benchmarks/visual_connectivity_fix_v1')
OUT=Path('benchmarks/urgent_ocr_fix')
def csvrows(p):return list(csv.DictReader(p.open(encoding='utf8')))
def lines(p):return [json.loads(l) for l in p.open(encoding='utf8')]
def dump(v):return json.dumps(v,ensure_ascii=True,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist() if isinstance(x,np.ndarray) else str(x))
def prepare():
 dataset={r['sha256']:r for r in csvrows(BASE/'phase_7a/dataset_manifest.csv')}
 comparisons=csvrows(BASE/'phase_7a_2/targeted_results_comparison.csv')
 failure_ids={r['sha256'] for r in comparisons if r['new_exact']=='False'}
 baselines={r['sha256']:r['response'] for r in lines(BASE/'phase_7a_2/targeted_mode_0_final.jsonl')}
 correct=lines(BASE/'phase_7a_2/correct_50_regression_final.jsonl')
 for r in correct:baselines[r['sha256']]=r['response']
 all_ids=failure_ids | {r['sha256'] for r in correct} | {r['sha256'] for r in comparisons if r['new_exact']=='True'}
 records=[]
 for sha in all_ids:
  r=dataset[sha]
  records.append(dict(r,baseline=baselines[sha],group='failed54' if sha in failure_ids else 'correct53'))
 (OUT/'manifest.json').write_text(dump(records))
 return records
def run(records,filename,flag):
 client=TestClient(main.app,raise_server_exceptions=False)
 os.environ['OCR_EXPERIMENTAL_RANKING']=str(flag)
 os.environ['OCR_VISUAL_SHADOW']='0'
 os.environ['OCR_VISUAL_ADAPTIVE']='0'
 original=reliability.choose
 with (OUT/filename).open('w',encoding='utf8',buffering=1) as stream:
  for i,r in enumerate(records,1):
   snapshots=[];log=io.StringIO()
   def capture(trials):
    snapshots.clear()
    for t in trials:
     snapshots.append({'trial':t.name,'family':t.family,'orientation':t.orientation,'value':t.value,
                       'pick':dict(t.pick),'field':dict(t.odo),'strength':t.strength(),
                       'provenance':t.provenance})
    return original(trials)
   photo=Path(r['path']);start=time.perf_counter()
   with contextlib.redirect_stdout(log),patch.object(reliability,'choose',side_effect=capture):
    response=client.post('/analyze',files={'file':(photo.name,photo.read_bytes(),'application/octet-stream')})
   body=response.json();elapsed=time.perf_counter()-start
   value=(body.get('extractedData',{}).get('odometer') or {}).get('value')
   old=(r['baseline'].get('extractedData',{}).get('odometer') or {}).get('value')
   result={'path':r['path'],'sha256':r['sha256'],'expected':r['expected_reading'],'group':r['group'],
           'baseline':r['baseline'],'response':body,'http':response.status_code,'seconds':elapsed,
           'trials':snapshots,'log':log.getvalue()}
   stream.write(dump(result)+'\n')
   print(i,photo.name,'old',old,'new',value,'expected',r['expected_reading'],
         'review',(body.get('extractedData',{}).get('odometer') or {}).get('requiresReview'),
         's',round(elapsed,2),flush=True)
if __name__=='__main__':
 records=prepare()
 if sys.argv[1]=='smoke':
  names={'od1.jpg','odo_0139.jpg','odo_0309.jpg','odo_0504.jpg','ODO V 6.jpg','odo_0160.jpg',
         'odo_0557.jpg','odo_0166.jpg','odo_0681.jpg','od51.jpg','odo_0764.jpg','odo_0453.jpg'}
  run([r for r in records if Path(r['path']).name in names],'smoke_v1.jsonl',1)
 elif sys.argv[1]=='final':
  run(sorted(records,key=lambda r:(r['group']!='failed54',r['path'])),'final_results.jsonl',1)

