import requests,json,pathlib
p=pathlib.Path('experiments/specialized_ocr/research')
urls={'visionstate':'https://huggingface.co/api/models/oleost/visionstate-wheel-reader/tree/main',
'visionstate_card':'https://huggingface.co/oleost/visionstate-wheel-reader/raw/main/README.md'}
for repo in ['OICWS/lcd-digit-recognition','chamandeep617/Odometer_Reading_Extraction','Suikyoo/meter-ocr','topdu/openocr']:
 name=repo.split('/')[-1];urls[name]='https://api.github.com/repos/'+repo+'/git/trees/HEAD?recursive=1'
 urls[name+'_readme']='https://raw.githubusercontent.com/'+repo+'/HEAD/README.md'
 urls[name+'_releases']='https://api.github.com/repos/'+repo+'/releases'
for name,url in urls.items():
 try:
  r=requests.get(url,timeout=25);(p/(name+'.txt')).write_text(r.text,encoding='utf8')
  print(name,r.status_code)
  if name=='visionstate' or name.endswith('releases'): print(r.text[:2000])
  elif not name.endswith(('readme','card')):
   print([(a['path'],a.get('size')) for a in r.json().get('tree',[]) if any(x in a['path'].lower() for x in ['.onnx','.pt','.pth','.h5','license','requirements','ocr_reader','common.py','infer'])][:50])
 except Exception as e:print(name,str(e))
