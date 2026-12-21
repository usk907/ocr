from metrics import *
import sys
sys.path.insert(0,str(D.parents[1]))
import main
from fastapi.testclient import TestClient
paths=[Path(l['image']) for l in truth['A']]
expected=records(D/'batch_results.jsonl')
rows=[]
with TestClient(main.app) as client:
 assert client.get('/health').json()['status']=='ok'
 for i in [14,15,27,44,54,59,80, next(j for j,l in enumerate(truth['A'],1) if l['readability']=='Unreadable')]:
  path=paths[i-1]
  response=client.post('/analyze',files={'file':(path.name,path.read_bytes(),'image/jpeg')},data={'doc_type':'odometer'})
  response.raise_for_status()
  data=response.json()
  ref=expected[i-1]['result']
  assert set(data)==set(ref)
  for k in ['extractedData','status','redoRequired','candidateParameters','passUsed']:
   assert data[k]==ref[k],(path,k,data[k],ref[k])
  rows.append(dict(id=i,image=path.name,http=response.status_code,status=data['status'],redo=data['redoRequired'],
                   value=(data['extractedData'].get('odometer') or {}).get('value')))
save('http_smoke.csv',rows)
print('health and',len(rows),'multipart cases matched')
