"""Targeted validation, using the urgent run as the numerical baseline."""
import sys,os,json,time,contextlib,io,csv
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()))
import main
import numpy as np
from fastapi.testclient import TestClient
from analysis import targeted_recovery
OUT=Path('benchmarks/targeted_accuracy_improvement')
def dump(v):return json.dumps(v,ensure_ascii=True,default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist() if isinstance(a,np.ndarray) else str(a))
def run(records,name):
 os.environ['OCR_EXPERIMENTAL_RANKING']='1'
 os.environ['OCR_VISUAL_SHADOW']='0'
 os.environ['OCR_VISUAL_ADAPTIVE']='0'
 client=TestClient(main.app,raise_server_exceptions=False)
 with (OUT/name).open('w',encoding='utf8',buffering=1) as f:
  for i,r in enumerate(records,1):
   path=Path(r['path']);log=io.StringIO();events=[]
   os.environ['OCR_RECOVERY_DEBUG_DIR']=str(OUT/'debug_images'/path.stem.replace(' ','_'))
   start=time.perf_counter()
   with contextlib.redirect_stdout(log),patch.object(targeted_recovery,'emit_recovery',side_effect=events.append):
    res=client.post('/analyze',files={'file':(path.name,path.read_bytes(),'application/octet-stream')})
   body=res.json();item=body.get('extractedData',{}).get('odometer') or {}
   result={'path':r['path'],'sha256':r['sha256'],'group':r['group'],'expected':r['expected'],
           'baseline':r['response'],'response':body,'http':res.status_code,'seconds':time.perf_counter()-start,
           'events':events,'log':log.getvalue()}
   f.write(dump(result)+'\n')
   print(i,path.name,'was',(r['response'].get('extractedData',{}).get('odometer') or {}).get('value'),
         'now',item.get('value'),'reference',r['expected'],'s',round(result['seconds'],2),flush=True)
if __name__=='__main__':
 records=json.loads((OUT/'manifest.json').read_text())
 if sys.argv[1]=='smoke':
  names={'odo_0139.jpg','odo_0504.jpg','odo_0722.jpg','odo_0763.jpg','odo_0764.jpg','od44.jpg','od80.jpg',
         'odo_0166.jpg','odo_0681.jpg','odo_0106.jpg','odo_0536.jpg','odo_0056.jpg'}
  run([r for r in records if Path(r['path']).name in names],sys.argv[2] if len(sys.argv)>2 else 'smoke.jsonl')
 elif sys.argv[1]=='final':
  run(sorted(records,key=lambda r:(r['group']!='failed51',r['path'])),'final_results.jsonl')

