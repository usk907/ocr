import copy,hashlib,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from geometry import transform,points,render,quad_valid
from store import Store,DEFAULT,sha
from app import create_app
import datasets

class GeometryTests(unittest.TestCase):
    def test_exif_all_eight_pixel_exact(self):
        raw=np.arange(5*9*3,dtype=np.uint8).reshape(5,9,3)
        for exif in range(1,9):
            image=Image.fromarray(raw);image.getexif()[274]=exif
            expected=np.array(ImageOps.exif_transpose(image))
            m,size=transform(9,5,exif)
            np.testing.assert_array_equal(render(raw,m,size),expected)
    def test_cardinal_and_fine_inverse(self):
        q=[[0,0],[200,0],[200,100],[0,100],[70,40]]
        for exif in range(1,9):
            for angle in (0,90,180,270):
                m,size=transform(200,100,exif,angle,13.7)
                np.testing.assert_allclose(points(points(q,m),np.linalg.inv(m)),q,atol=1e-10)
    def test_invalid_quad(self):
        self.assertFalse(quad_valid([[0,0],[20,20],[20,0],[0,20]],30,30))

class StudioTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.images=self.root/'original images';self.images.mkdir();rng=np.random.default_rng(123)
        for i in range(24):Image.fromarray(rng.integers(0,256,(40,90,3),dtype=np.uint8)).save(self.images/f'image {i:02}.png')
        (self.images/'duplicate.png').write_bytes((self.images/'image 00.png').read_bytes())
        self.before={p.name:sha(p) for p in self.images.iterdir()}
        self.store=Store(self.root/'data');self.store.scan(self.images)
        self.rows=self.store.images();self.byname={r['path']:r for r in self.rows}
        self.manifest=self.root/'fixed20.json';self.manifest.write_text(json.dumps({'images':[{'filename':f'image {i:02}.png','relative_path':f'image {i:02}.png'} for i in range(20)]}))
        datasets.benchmark(self.store,self.manifest)
    def tearDown(self):
        self.assertEqual(self.before,{p.name:sha(p) for p in self.images.iterdir()});self.temp.cleanup()
    def annotate(self,name,**values):
        r=self.store.get(self.byname[name]['id']);a={**copy.deepcopy(DEFAULT),**values}
        return self.store.save(r['id'],a,r['version'])
    def test_persistence_revision_and_verified_lock(self):
        r=self.annotate('image 00.png',bbox=[10,10,80,30],region_visible=True,readable=True,digits='000123.4',mileage='123.4',human_verified=True,status='completed')
        reopened=Store(self.root/'data');self.assertEqual(reopened.get(r['id'])['annotation']['digits'],'000123.4')
        with self.assertRaisesRegex(ValueError,'locked'):reopened.save(r['id'],r['annotation'],r['version'])
        with self.assertRaisesRegex(ValueError,'Version conflict'):reopened.save(r['id'],r['annotation'],0,True)
        a=r['annotation'];a['notes']='Explicit correction';reopened.save(r['id'],a,r['version'],True)
        with reopened.db() as db:self.assertEqual(db.execute('SELECT count(*) FROM changes').fetchone()[0],2)
        path=Path(reopened.backup());self.assertTrue((path/'annotations.csv').is_file());self.assertTrue((path/'annotations.sqlite3').is_file())
    def test_exports_verified_only_and_unreadable_detection(self):
        self.annotate('image 00.png',bbox=[10,10,80,30],region_visible=True,readable=True,digits='000123',mileage='123',human_verified=True,status='completed',orientation=90)
        self.annotate('image 01.png',polygon=[[10,10],[75,8],[80,30],[12,32]],region_visible=True,readable=False,human_verified=True,status='completed')
        self.annotate('image 02.png',hard_negative=True,negative_reason='fuel_indicator',human_verified=True,status='completed')
        self.annotate('image 03.png',bbox=[10,10,80,30],region_visible=True,readable=True,digits='123',mileage='123',human_verified=False,status='completed')
        with self.assertRaisesRegex(ValueError,'Review'):datasets.export(self.store)
        plan=datasets.split_plan(self.store,reviewed=True);out=Path(datasets.export(self.store,True))
        labels=list((out/'yolo/labels').rglob('*.txt'));self.assertEqual(len(labels),3)
        neg=self.byname['image 02.png']['id'];self.assertEqual((out/'yolo/labels'/plan['assignments'][neg]/(neg+'.txt')).read_text(),'')
        recognition=''.join(p.read_text() for p in (out/'openocr').glob('*.txt'));self.assertIn('\t000123\n',recognition);self.assertEqual(len(recognition.splitlines()),1)
        report=json.loads((out/'quality_report.json').read_text());self.assertEqual(report['export_counts']['unreadable_detection_only'],1)
        self.assertEqual(len(list((out/'yolo_obb/labels').rglob('*.txt'))),2)
        r=self.store.get(self.byname['image 03.png']['id']);self.store.save(r['id'],r['annotation'],r['version'])
        with self.assertRaisesRegex(ValueError,'Review'):datasets.export(self.store)
    def test_duplicates_groups_and_benchmark_leakage(self):
        a=self.byname['image 00.png']['id'];b=self.byname['duplicate.png']['id']
        groups,report=datasets.clusters(self.rows);self.assertIn([b,a],report['exact_pairs'] if [b,a] in report['exact_pairs'] else [[y,x] for x,y in report['exact_pairs']])
        with self.assertRaises(ValueError):datasets.split_plan(self.store,{a:'test'})
        plan=datasets.split_plan(self.store,reviewed=True);self.assertEqual(plan['assignments'][a],plan['assignments'][b])
        self.assertFalse(any(plan['assignments'][i]=='test' for i in self.store.meta('benchmark_ids')))
    def test_missing_benchmark_and_invalid_annotations(self):
        self.store.setmeta('benchmark_ids',[])
        with self.assertRaisesRegex(ValueError,'fixed20'):datasets.split_plan(self.store)
        r=self.rows[0]
        with self.assertRaises(ValueError):self.store.save(r['id'],{**DEFAULT,'bbox':[-1,0,20,20]},0)
        with self.assertRaises(ValueError):self.store.save(r['id'],{**DEFAULT,'hard_negative':True},0)
    def test_http_proposal_import_and_local_boundary(self):
        client=TestClient(create_app(self.root/'data'))
        rows=client.get('/api/state').json()['images'];self.assertEqual(len(rows),25)
        item=self.byname['image 00.png'];self.assertEqual(client.get('/api/image/'+item['id']).status_code,200)
        self.assertEqual(client.post('/api/backup',json={},headers={'Origin':'https://external.example'}).status_code,403)
        labels=self.root/'labels';labels.mkdir();(labels/'image 00.txt').write_text('0 0.5 0.5 0.7 0.4 0.99\n')
        result=client.post('/api/import-yolo',json={'labels_directory':str(labels),'coordinate_space':'raw'})
        self.assertEqual(result.status_code,200);self.assertEqual(result.json()['imported'],1)
        a=self.store.get(item['id'])['annotation'];self.assertFalse(a['human_verified']);self.assertFalse(a['hard_negative']);self.assertEqual(a['proposals'][0]['status'],'pending')
        self.assertEqual(client.post('/api/splits',json={'reviewed':True}).status_code,400)

if __name__=='__main__':unittest.main()
