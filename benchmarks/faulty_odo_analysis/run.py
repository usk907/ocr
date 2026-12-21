from pathlib import Path
import sys,io,asyncio,json,hashlib,traceback,shutil
import cv2,numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]))
import main,analog_deskew
from analysis.decimal_wheel import _extract_wheel_core,analyze_decimal_wheel
from starlette.datastructures import UploadFile
def profile(f,event,v):
    if event!='return':return
    c=f.f_code
    if c==main.run_ocr.__code__:
        l=f.f_back.f_locals
        frames.append(f.f_locals['img'])
        passes.append(dict(angle=l.get('angle'),detections=v))
    elif c==main.parse_odometer.__code__:
        l=f.f_locals
        passes[-1].update(parsed=v,candidates=l.get('numeric_candidates'),pick=l.get('odo_pick'))
    elif c==_extract_wheel_core.__code__ and v is not None:
        wheels.append(v if isinstance(v,np.ndarray) else v[0])
    elif c==analyze_decimal_wheel.__code__:
        passes[-1].setdefault('wheel',[]).append(v)
    elif c==main.run_best_pass.__code__ and v:
        for p in passes:p['selected']=p['detections'] is v[0]
def encode(x):
    if isinstance(x,np.ndarray):return x.tolist()
    return x.item()
for i,path in enumerate(sorted(p for p in Path('dataset/faulty_odo').rglob('*') if p.is_file()),1):
    folder=D/'debug_images'/f'{i:02}'
    folder.mkdir(parents=True,exist_ok=True)
    out=folder/'trace.json'
    if out.exists():continue
    data=path.read_bytes()
    img=cv2.imdecode(np.frombuffer(data,np.uint8),1)
    frames=[];passes=[];wheels=[]
    r=dict(id=i,image=str(path),sha256=hashlib.sha256(data).hexdigest(),width=img.shape[1],height=img.shape[0],passes=passes,error=None)
    try:
        sys.setprofile(profile)
        r['result']=asyncio.run(main.analyze_image(file=UploadFile(file=io.BytesIO(data),filename=path.name),url=None,image_url=None,doc_type='odometer'))
    except Exception:
        r['error']=traceback.format_exc()
    finally:sys.setprofile(None)
    shutil.copyfile(path,folder/'original.jpg')
    for j,a in enumerate(wheels):
        if isinstance(a,np.ndarray):cv2.imwrite(str(folder/f'wheel{j}.png'),a)
    for j,(a,p) in enumerate(zip(frames,passes)):
        name=['input','cw','ccw','adaptive'][j] if j<4 else 'deskew'+str(p['angle'])
        p['frame']=str(j)+'_'+name
        cv2.imwrite(str(folder/(p['frame']+'.jpg')),a)
        b=a.copy()
        for d in p['detections']:
            color=(0,200,0) if d['box']==(p.get('pick') or {}).get('box') else (0,80,255) if any(q['box']==d['box'] for q in p.get('candidates',[])) else (255,180,0)
            cv2.polylines(b,[np.int32(d['box'])],True,color,2)
        cv2.imwrite(str(folder/(p['frame']+'_boxes.jpg')),b)
    out.write_text(json.dumps(r,default=encode,indent=1))
    print(i, bool(r['error']),flush=True)
