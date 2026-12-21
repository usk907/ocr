import csv,hashlib,io,json,sqlite3,uuid
from datetime import datetime,timezone
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
from contextlib import contextmanager,closing
from geometry import quad_valid

def now():return datetime.now(timezone.utc).isoformat()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
DEFAULT={'bbox':None,'polygon':None,'orientation':0,'fine_angle':0,'digits':'','mileage':'','unit':'unknown',
    'display_type':'unknown','decimal_present':'unknown','decimal_position':None,'fractional_wheel':'unknown',
    'glare':'unknown','blur':'unknown','partially_visible':False,'region_visible':False,'readable':False,
    'hard_negative':False,'negative_reason':'','vehicle_group':'','dashboard_group':'','status':'unannotated',
    'human_verified':False,'notes':'','proposals':[]}

class Store:
    def __init__(self,directory):
        self.directory=Path(directory).resolve();self.directory.mkdir(parents=True,exist_ok=True)
        self.db_path=self.directory/'annotations.sqlite3'
        with self.db() as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS images(id TEXT PRIMARY KEY,path TEXT UNIQUE,sha TEXT,w INT,h INT,exif INT,dhash TEXT,annotation TEXT,version INT DEFAULT 0);
            CREATE TABLE IF NOT EXISTS changes(id INTEGER PRIMARY KEY,image_id TEXT,at TEXT,before_json TEXT,after_json TEXT);
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);''')
    @contextmanager
    def db(self):
        db=sqlite3.connect(self.db_path);db.row_factory=sqlite3.Row
        try:
            db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
            with db:yield db
        finally:db.close()
    def meta(self,key,default=None):
        with self.db() as db:r=db.execute('SELECT value FROM meta WHERE key=?',(key,)).fetchone()
        return json.loads(r[0]) if r else default
    def setmeta(self,key,value):
        with self.db() as db:db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',(key,json.dumps(value)))
    def root(self):return Path(self.meta('dataset_root',''))
    def scan(self,root):
        root=Path(root).expanduser().resolve()
        if not root.is_dir():raise ValueError('Dataset directory does not exist')
        if root==self.directory or self.directory.is_relative_to(root):raise ValueError('Dataset must not contain application data directory')
        old=self.meta('dataset_root')
        if old and Path(old)!=root:raise ValueError('Use a separate data directory/database for a different dataset')
        records=[];invalid=[]
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in ('.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff','.jfif'):continue
            if not path.resolve().is_relative_to(root):raise ValueError('Dataset symlink escapes root')
            try:
                digest=sha(path)
                with Image.open(path) as image:
                    w,h=image.size;exif=int(image.getexif().get(274,1))
                    thumb=np.array(ImageOps.exif_transpose(image).convert('L').resize((9,8)))
                    dhash=''.join('1' if v else '0' for v in (thumb[:,1:]>thumb[:,:-1]).ravel())
                records.append((digest,path.relative_to(root).as_posix(),w,h,exif,dhash))
            except Exception as exc:invalid.append({'path':str(path.relative_to(root)),'error':str(exc)})
        with self.db() as db:
            for digest,path,w,h,exif,dhash in records:
                existing=db.execute('SELECT sha FROM images WHERE path=?',(path,)).fetchone()
                if existing and existing['sha']!=digest:raise ValueError('Original image changed: '+path)
                db.execute('INSERT OR IGNORE INTO images VALUES (?,?,?,?,?,?,?,?,0)',(uuid.uuid5(uuid.NAMESPACE_URL,path).hex,path,digest,w,h,exif,dhash,json.dumps(DEFAULT)))
            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',('dataset_root',json.dumps(str(root))))
            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',('invalid_images',json.dumps(invalid)))
        return {'registered':len(records),'invalid':invalid}
    def images(self):
        with self.db() as db:rows=db.execute('SELECT * FROM images ORDER BY path').fetchall()
        return [self.unpack(r) for r in rows]
    def unpack(self,r):
        d=dict(r);d['annotation']=json.loads(d['annotation']);return d
    def get(self,id):
        with self.db() as db:r=db.execute('SELECT * FROM images WHERE id=?',(id,)).fetchone()
        if not r:raise ValueError('Unknown image')
        return self.unpack(r)
    def image_path(self,item):
        p=(self.root()/item['path']).resolve()
        if not p.is_relative_to(self.root().resolve()):raise ValueError('Invalid stored path')
        return p
    def validate(self,item,a):
        unknown=set(a)-set(DEFAULT)
        if unknown:raise ValueError('Unknown fields: '+str(sorted(unknown)))
        a={**DEFAULT,**a};w,h=item['w'],item['h']
        if a['orientation'] not in (0,90,180,270) or not -45<=float(a['fine_angle'])<=45:raise ValueError('Invalid angle')
        for key,values in {'unit':['km','miles','unknown'],'display_type':['mechanical','digital','unknown'],
            'decimal_present':['yes','no','unknown'],'fractional_wheel':['yes','no','unknown'],
            'glare':['none','mild','severe','unknown'],'blur':['none','mild','severe','unknown'],
            'status':['unannotated','draft','completed','skipped'],
            'negative_reason':['','speedometer','fuel_indicator','trip_meter','dashboard_text','other']}.items():
            if a[key] not in values:raise ValueError('Invalid '+key)
        for key in ('partially_visible','region_visible','readable','hard_negative','human_verified'):
            if type(a[key]) is not bool:raise ValueError(key+' must be boolean')
        if not isinstance(a['digits'],str) or (a['digits'] and not __import__('re').fullmatch(r'\d+(?:\.\d+)?',a['digits'])):raise ValueError('Digit string must retain displayed digits, with optional decimal')
        if a['mileage']!='':
            from decimal import Decimal
            value=Decimal(str(a['mileage']))
            if not value.is_finite() or value<0:raise ValueError('Invalid manually verified mileage')
        if a['bbox'] is not None:
            x,y,x2,y2=map(float,a['bbox'])
            if not(0<=x<x2<=w and 0<=y<y2<=h):raise ValueError('Box out of bounds')
            a['bbox']=[x,y,x2,y2]
        if a['polygon'] is not None and not quad_valid(a['polygon'],w,h):raise ValueError('Polygon must be convex, cyclic, four points inside original image')
        if a['polygon']:
            q=np.asarray(a['polygon'],float)
            a['bbox']=[float(q[:,0].min()),float(q[:,1].min()),float(q[:,0].max()),float(q[:,1].max())]
        if a['readable'] and not a['region_visible']:raise ValueError('Readable odometer must be visible')
        if a['decimal_position'] is not None and (type(a['decimal_position']) is not int or not 0<=a['decimal_position']<=len(a['digits'].replace('.',''))):raise ValueError('Invalid decimal position')
        if a['hard_negative'] and (a['region_visible'] or a['bbox'] or a['polygon'] or not a['negative_reason']):raise ValueError('Hard negative requires a reason and no odometer region')
        if a['human_verified']:
            if a['status']!='completed':raise ValueError('Verified annotation must be completed')
            if not a['hard_negative'] and (not a['region_visible'] or not(a['bbox'] or a['polygon'])):raise ValueError('Verified positive requires visible odometer geometry')
            if a['readable'] and (not a['digits'] or a['mileage']==''):raise ValueError('Readable verified image requires digits and manually verified mileage')
        return a
    def save(self,id,a,version,replace_verified=False):
        item=self.get(id);a=self.validate(item,a)
        if sha(self.image_path(item))!=item['sha']:raise ValueError('Original image SHA-256 changed')
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            current=db.execute('SELECT * FROM images WHERE id=?',(id,)).fetchone()
            if current['version']!=version:raise ValueError('Version conflict: reload before saving')
            if json.loads(current['annotation'])['human_verified'] and not replace_verified:raise ValueError('Verified annotation is locked; explicit replacement confirmation required')
            after=json.dumps(a,ensure_ascii=False)
            db.execute('INSERT INTO changes(image_id,at,before_json,after_json) VALUES (?,?,?,?)',(id,now(),current['annotation'],after))
            db.execute('UPDATE images SET annotation=?,version=version+1 WHERE id=?',(after,id))
            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',('last_image',json.dumps(id)))
            db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',('split_reviewed',json.dumps(False)))
        # A changed annotation invalidates all previously reviewed/finalized splits.
        return self.get(id)
    def backup(self):
        dest=self.directory/'backups'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f');dest.mkdir(parents=True)
        with self.db() as source:
            source.execute('BEGIN')
            rows=[self.unpack(r) for r in source.execute('SELECT * FROM images ORDER BY path').fetchall()]
            (dest/'annotations.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
            with (dest/'annotations.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=['id','path','sha','w','h','version']+list(DEFAULT));w.writeheader()
                for row in rows:w.writerow({**{k:row[k] for k in ('id','path','sha','w','h','version')},**{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row['annotation'].items()}})
            with closing(sqlite3.connect(dest/'annotations.sqlite3')) as target:source.backup(target)
        return str(dest)
