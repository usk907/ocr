import hashlib,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import runner
from geometry_trace import GeometryTrace

class FakeRapid:
    def detect_recognize(self,image):
        h,w=image.shape[:2]
        return [{'text':'ODO 123456 km','confidence':.98,'box':[[w*.2,h*.35],[w*.8,h*.35],[w*.8,h*.55],[w*.2,h*.55]]}]
    def recognize(self,crops):return SimpleNamespace(txts=['123456']*len(crops),scores=[.98]*len(crops))
class FakeDetector:
    def detect(self,image):return [{'box':[10,10,image.shape[1]-20,image.shape[0]-20],'score':.99}]
class BrokenRecognizer:
    def recognize(self,crops):raise ValueError('synthetic inference failure')

class PackageTests(unittest.TestCase):
    def test_ordered_manifest_identity_and_missing_images(self):
        from manifest import preflight
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);items=[]
            for i in reversed(range(20)):
                name=f'image_{i}.png';cv2.imwrite(str(root/name),np.full((12,24,3),i,np.uint8))
                items.append({'filename':name,'relative_path':name})
            manifest=root/'custom_test_20.json';manifest.write_text(json.dumps({'images':items}))
            identity=preflight(root,manifest,20)
            self.assertEqual([r['filename'] for r in identity['images']],[r['filename'] for r in items])
            self.assertEqual(identity,preflight(root,manifest,20))
            cv2.imwrite(str(root/'image_19.png'),np.zeros((12,24,3),np.uint8))
            self.assertNotEqual(identity['ordered_dataset_sha256'],preflight(root,manifest,20)['ordered_dataset_sha256'])
            (root/'image_0.png').unlink()
            with self.assertRaises(FileNotFoundError):preflight(root,manifest,20)
    def test_duplicate_and_missing_manifest_rejected(self):
        from manifest import preflight
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaises(FileNotFoundError):preflight(root,root/'absent.json',20)
            (root/'one.png').write_bytes(b'synthetic')
            manifest=root/'m.json';manifest.write_text(json.dumps(['one.png']*20))
            with self.assertRaisesRegex(ValueError,'duplicate'):preflight(root,manifest,20)
    def test_vendored_sources_match(self):
        package=Path(runner.__file__).parent
        for item in json.loads((package/'SOURCE_PROVENANCE.json').read_text()):
            if item['extraction']=='byte-for-byte':self.assertEqual(hashlib.sha256((package/'legacy'/item['source']).read_bytes()).hexdigest(),item['sha256'])
    def test_coordinate_roundtrip(self):
        with GeometryTrace() as trace:
            image=np.zeros((80,120,3),np.uint8);trace.put(image,np.eye(3))
            crop=image[10:60,20:100];rot=cv2.rotate(crop,cv2.ROTATE_90_CLOCKWISE)
            small=cv2.resize(rot,(25,40))
            actual=trace.points(small,[[0,0]])[0]
            # small(0,0) maps to rotated(.5,.5), then crop(.5,48.5)
            np.testing.assert_allclose(actual,[20.5,58.5])
    def test_geometry_restores_opencv_on_error(self):
        original=cv2.resize
        with self.assertRaises(ValueError):
            with GeometryTrace():raise ValueError('test')
        self.assertIs(original,cv2.resize)
    def test_missing_artifact_fails_without_download(self):
        from adapters import local_file
        with self.assertRaises(FileNotFoundError):local_file('/definitely_missing/model.onnx')
    def test_network_blocked(self):
        import socket
        with runner.offline(),self.assertRaises(RuntimeError):socket.create_connection(('example.com',443))
    def test_openocr_error_falls_back(self):
        engine=runner.HybridEngine(FakeRapid(),FakeDetector(),BrokenRecognizer())
        r=engine.recognize_crops([np.zeros((48,160,3),np.uint8)])
        self.assertEqual(r.txts,['123456']);self.assertTrue(any('fallback' in e['path'] for e in engine.events))
    def test_same_image_all_modes_both_policies(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);image=root/'input.png'
            cv2.imwrite(str(image),np.full((120,320,3),120,np.uint8));before=image.read_bytes()
            for mode,det,rec in [('rapidocr_baseline',None,None),('yolo_rapidocr',FakeDetector(),None),('yolo_openocr',FakeDetector(),BrokenRecognizer())]:
                for policy in ('legacy','v2'):
                    out=root/(mode+policy);out.mkdir()
                    record=runner.evaluate_one(image,out,mode,policy,FakeRapid(),det,rec)
                    self.assertIn('selected_reading',record);self.assertIn('candidate_score',record)
                    self.assertTrue(Path(record['diagnostic']).is_file())
                    self.assertTrue(record['source_coordinate_quad'] is not None)
                    self.assertEqual(image.read_bytes(),before)
    def test_wrong_subset_fails_before_model_init(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);manifest=root/'manifest.json';manifest.write_text('[]')
            with self.assertRaisesRegex(ValueError,'20-image'):runner.evaluate({'dataset_root':str(root),'manifest':str(manifest)})

if __name__=='__main__':unittest.main()
