import sys,asyncio,io,contextlib,json,time,os
from pathlib import Path
R=Path(r'C:\Users\kusha\ocr');sys.path.insert(0,str(R))
for k in ('OCR_VISUAL_SHADOW','OCR_VISUAL_ADAPTIVE','OCR_EXPERIMENTAL_RANKING','OCR_ADDITIONAL_RECOVERY','OCR_ADDITIONAL_RECOVERY_SHADOW'):os.environ[k]='0'
import main
from starlette.datastructures import UploadFile
import psutil
def _get_rss_mb():
 m=psutil.Process().memory_info()
 return round(m.rss/1048576,2),round(m.peak_wset/1048576,2)
rows=[]
for name in ('od1.jpg','od51.jpg','odo_0139.jpg'):
 p=R/'training/original_images'/name
 with contextlib.redirect_stdout(io.StringIO()):
  s=time.perf_counter();result=asyncio.run(main.analyze_image(file=UploadFile(file=io.BytesIO(p.read_bytes()),filename=name),url=None,image_url=None,doc_type='odometer'))
 rss,peak=_get_rss_mb();rows.append({'file':name,'seconds':time.perf_counter()-s,'rss_mb':rss,'peak_working_set_mb':peak,'scope':'3-image supplemental process measurement on local Windows; not server simulation'})
Path(__file__).resolve().parents[1].joinpath('outputs/accuracy_rules_v2/memory_sample.json').write_text(json.dumps(rows,indent=2));print(rows)
