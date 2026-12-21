import requests,pathlib,json
p=pathlib.Path('experiments/specialized_ocr/research')
urls={'meter_model':'https://raw.githubusercontent.com/Suikyoo/meter-ocr/master/server/models/digit_classifier.tflite','drive_headers':'https://drive.google.com/uc?export=download&id=1msPPXKcNly-uZW8oKFJ0wsTw2fWZPI6h','openocr_config':'https://raw.githubusercontent.com/topdu/openocr/main/configs/rec/svtrv2/repsvtr_ch.yml'}
for n,u in urls.items():
 try:
  r=requests.get(u,timeout=20,stream=True)
  if n=='meter_model':
   (p/'meter_model_headers.json').write_text(json.dumps(dict(r.headers)))
   print(n,r.status_code,'not downloaded due to unclear license')
  elif n=='drive_headers':
   (p/'drive_headers.json').write_text(json.dumps({'status':r.status_code,'headers':dict(r.headers),'url':r.url}))
   print(n,r.status_code)
  else:(p/(n+'.txt')).write_text(r.text)
  r.close()
 except Exception as e:print(n,e)
