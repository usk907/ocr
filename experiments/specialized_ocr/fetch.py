import requests,json,pathlib
p=pathlib.Path('experiments/specialized_ocr');research=p/'research'
urls={}
for model in ('wheels-v2.onnx','wheels-v3.onnx','LICENSE'):
 urls[model]='https://huggingface.co/oleost/visionstate-wheel-reader/resolve/main/'+model
for repo,files in {
'OICWS/lcd-digit-recognition':['ocr_reader.py','requirements.txt','training/scripts/train_crnn.py','LICENSE'],
'Suikyoo/meter-ocr':['training/common.py','training/train.py'],
'topdu/openocr':['QUICKSTART.md','docs/onnx.md','LICENSE','tools/infer/predict_rec.py'],
'chamandeep617/Odometer_Reading_Extraction':['cvision_project/LICENSE']
}.items():
 for f in files: urls[repo.split('/')[-1]+'_'+f.replace('/','_')]='https://raw.githubusercontent.com/'+repo+'/HEAD/'+f
for name in ['lcd-digit-recognition','openocr']:
 data=json.loads((research/(name+'_releases.txt')).read_text())
 for release in data:
  print(name,[(x['name'],x['size']) for x in release['assets']])
  if name=='lcd-digit-recognition':
   for a in release['assets']:
    if a['name'] in ('final_crnn.pth','crnn_config.json') and release==data[0]:urls[a['name']]=a['browser_download_url']
for name,url in urls.items():
 try:
  r=requests.get(url,timeout=45);print(name,r.status_code,len(r.content),flush=True)
  if r.ok:(p/name if name.endswith(('.onnx','.pth','.json')) else research/name).write_bytes(r.content)
 except Exception as e:print(e)
