"""Local annotation server. Launch only on loopback; no production imports."""
import io,json,os,threading,uuid
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
from PIL import Image
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse,Response
from fastapi.staticfiles import StaticFiles
from store import Store,sha
from geometry import transform,load_raw,render,points
import datasets

HERE=Path(__file__).resolve().parent
def create_app(directory=None,config=None):
    config=config or {}
    app=FastAPI(title='Odometer Annotation Studio V2');store=Store(directory or os.getenv('ODO_STUDIO_DATA',str(HERE/'data')));app.state.store=store
    lock=threading.Lock();models={}
    @app.middleware('http')
    async def local_only(request,call_next):
        if request.url.hostname not in ('127.0.0.1','localhost','testserver'):return Response('Loopback host required',403)
        origin=request.headers.get('origin')
        if origin and urlsplit(origin).netloc!=request.headers.get('host'):return Response('Same-origin requests required',403)
        try:return await call_next(request)
        except (ValueError,FileNotFoundError) as exc:return Response(json.dumps({'detail':str(exc)}),400,media_type='application/json')
    @app.exception_handler(ValueError)
    async def value_error(request,exc):return Response(json.dumps({'detail':str(exc)}),400,media_type='application/json')
    @app.exception_handler(FileNotFoundError)
    async def missing(request,exc):return Response(json.dumps({'detail':str(exc)}),400,media_type='application/json')
    @app.exception_handler(Exception)
    async def unexpected(request,exc):return Response(json.dumps({'detail':f'{type(exc).__name__}: {exc}'}),500,media_type='application/json')
    @app.get('/')
    def index():return FileResponse(HERE/'static/index.html')
    app.mount('/static',StaticFiles(directory=HERE/'static'),name='static')
    @app.get('/api/state')
    def state():return {'images':store.images(),'root':store.meta('dataset_root'),'last_image':store.meta('last_image'),
        'splits':store.meta('splits',{}),'split_reviewed':store.meta('split_reviewed',False),'benchmark_ids':store.meta('benchmark_ids',[]),'preferences':config}
    @app.post('/api/load')
    def load(body:dict):return store.scan(body['directory'])
    @app.post('/api/pick-directory')
    def picker():
        import tkinter as tk
        from tkinter import filedialog
        root=tk.Tk();root.withdraw();root.attributes('-topmost',True)
        try:path=filedialog.askdirectory(title='Select original dataset directory (read-only inputs)')
        finally:root.destroy()
        return {'directory':path}
    @app.get('/api/image/{id}')
    def image(id:str):
        item=store.get(id);p=store.image_path(item)
        if sha(p)!=item['sha']:raise ValueError('Original image changed')
        raw=load_raw(p);m,size=transform(item['w'],item['h'],item['exif']);output=render(raw,m,size)
        b=io.BytesIO();Image.fromarray(output).save(b,format='PNG')
        return Response(b.getvalue(),media_type='image/png',headers={'Cache-Control':'no-store'})
    @app.put('/api/annotation/{id}')
    def save(id:str,body:dict):
        result=store.save(id,body['annotation'],int(body['version']),body.get('confirm_replace_verified') is True)
        if result['annotation']['status']=='completed':store.backup()
        return result
    @app.post('/api/cursor/{id}')
    def cursor(id:str):store.get(id);store.setmeta('last_image',id);return {'ok':True}
    @app.get('/api/history/{id}')
    def history(id:str):
        with store.db() as db:rows=db.execute('SELECT * FROM changes WHERE image_id=? ORDER BY id DESC',(id,)).fetchall()
        return [dict(r) for r in rows]
    @app.post('/api/backup')
    def backup():return {'path':store.backup()}
    @app.get('/api/duplicates')
    def duplicates():groups,report=datasets.clusters(store.images());return {**report,'components':groups}
    @app.post('/api/benchmark')
    def benchmark(body:dict):return datasets.benchmark(store,body['manifest'])
    @app.post('/api/splits')
    def splits(body:dict):
        if body.get('reviewed') and body.get('confirm_group_review') is not True:raise ValueError('Explicit vehicle/dashboard group review confirmation required')
        return datasets.split_plan(store,body.get('assignments'),body.get('reviewed',False))
    @app.post('/api/export')
    def export(body:dict):return {'path':datasets.export(store,bool(body.get('obb',False)))}
    def add_proposals(item,proposals):
        a=item['annotation']
        if a['human_verified']:raise ValueError('Verified annotation locked; proposals cannot overwrite it')
        a['proposals'].extend(proposals);return store.save(item['id'],a,item['version'])
    @app.post('/api/import-yolo')
    def import_yolo(body:dict):
        root=Path(body['labels_directory']).resolve();report={'imported':0,'missing':[],'verified_locked':[]}
        if not root.is_dir():raise ValueError('Labels directory missing')
        for item in store.images():
            file=root/Path(item['path']).with_suffix('.txt')
            if not file.is_file():
                candidates=list(root.rglob(Path(item['path']).stem+'.txt'))
                if len(candidates)>1:raise ValueError('Ambiguous labels for '+item['path'])
                if candidates:file=candidates[0]
            if not file.is_file():report['missing'].append(item['path']);continue
            if item['annotation']['human_verified']:report['verified_locked'].append(item['path']);continue
            m,size=transform(item['w'],item['h'],item['exif'],body.get('orientation',0),body.get('fine_angle',0))
            space=body.get('coordinate_space','raw')
            if space not in ('raw','preview'):raise ValueError('Choose raw or preview coordinates')
            w,h=(item['w'],item['h']) if space=='raw' else size;proposals=[]
            for line in file.read_text().splitlines():
                values=list(map(float,line.split()))
                if len(values) not in (5,6,9):raise ValueError('YOLO row requires class+xywh[+confidence] or class+8 polygon coordinates')
                if not np.isfinite(values).all() or values[0]<0 or values[0]!=int(values[0]):raise ValueError('Invalid YOLO numeric values/class ID')
                if len(values)==6 and not 0<=values[5]<=1:raise ValueError('Confidence must be between0 and1')
                if len(values)==9:q=np.array(values[1:]).reshape(4,2)*[w,h];confidence=None
                else:
                    _,cx,cy,bw,bh=values[:5];q=np.array([[cx-bw/2,cy-bh/2],[cx+bw/2,cy-bh/2],[cx+bw/2,cy+bh/2],[cx-bw/2,cy+bh/2]])*[w,h];confidence=values[5] if len(values)==6 else None
                if space=='preview':q=points(q,np.linalg.inv(m))
                from geometry import quad_valid
                if not quad_valid(q,item['w'],item['h']):raise ValueError('Imported proposal outside original bounds')
                proposals.append({'id':uuid.uuid4().hex,'polygon':q.tolist(),'confidence':confidence,'class_id':int(values[0]),'orientation':body.get('orientation',0),'fine_angle':body.get('fine_angle',0),'source':'imported_yolo','status':'pending'})
            if proposals:add_proposals(item,proposals);report['imported']+=len(proposals)
        return report
    @app.post('/api/propose/{id}')
    def propose(id:str,body:dict):
        item=store.get(id)
        if item['annotation']['human_verified']:raise ValueError('Verified annotation locked')
        model_path=Path(body['model_path']).resolve()
        if not model_path.is_file():raise ValueError('Supply an existing local model file; downloads disabled')
        os.environ['YOLO_AUTOINSTALL']='False';os.environ['YOLO_OFFLINE']='True';os.environ['YOLO_CONFIG_DIR']=str(store.directory/'model_settings')
        with lock:
            from ultralytics import YOLO
            key=str(model_path)
            if key not in models:models.clear();models[key]=YOLO(key,task='detect')
            a=item['annotation'];m,size=transform(item['w'],item['h'],item['exif'],a['orientation'],a['fine_angle'])
            if sha(store.image_path(item))!=item['sha']:raise ValueError('Original changed')
            frame=render(load_raw(store.image_path(item)),m,size)
            result=models[key].predict(frame[:,:,::-1],device=body.get('device','cpu'),conf=float(body.get('confidence',.25)),verbose=False,save=False)[0]
            proposals=[]
            if result.boxes is not None:
                for xyxy,conf,cls in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy(),result.boxes.cls.cpu().numpy()):
                    x,y,x2,y2=xyxy;q=points([[x,y],[x2,y],[x2,y2],[x,y2]],np.linalg.inv(m));q[:,0]=np.clip(q[:,0],0,item['w']);q[:,1]=np.clip(q[:,1],0,item['h'])
                    proposals.append({'id':uuid.uuid4().hex,'polygon':q.tolist(),'confidence':float(conf),'class_id':int(cls),'orientation':a['orientation'],'fine_angle':a['fine_angle'],'source':'local_yolo','status':'pending'})
        return add_proposals(item,proposals) if proposals else item  # No detection does not imply hard negative.
    return app

if __name__=='__main__':
    import uvicorn,argparse
    parser=argparse.ArgumentParser();parser.add_argument('--config');args=parser.parse_args();config={}
    if args.config:
        cfgpath=Path(args.config).resolve();config=json.loads(cfgpath.read_text(encoding='utf-8'))
        if config.get('host','127.0.0.1') not in ('localhost','127.0.0.1'):raise ValueError('Studio is loopback-only')
        if config.get('data_directory') and 'ODO_STUDIO_DATA' not in os.environ:os.environ['ODO_STUDIO_DATA']=str((cfgpath.parent/config['data_directory']).resolve())
    uvicorn.run(create_app(config=config),host='127.0.0.1',port=int(os.getenv('ODO_STUDIO_PORT',config.get('port',8790))),reload=False)
