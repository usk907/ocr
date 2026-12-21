import requests,json,pathlib
p=pathlib.Path('experiments/specialized_ocr')
items=[('openocr_rec_model.onnx','https://github.com/Topdu/OpenOCR/releases/download/develop0.0.1/openocr_rec_model.onnx'),('openocr_dict.txt','https://raw.githubusercontent.com/topdu/openocr/main/tools/utils/ppocr_keys_v1.txt')]
for n,u in items:
 try:
  r=requests.get(u,timeout=60);print(n,r.status_code,len(r.content),flush=True)
  if r.ok:(p/n).write_bytes(r.content)
 except Exception as e:print(e)
