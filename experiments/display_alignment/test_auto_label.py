import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
from PIL import Image
import auto_label


class BatchChecks(unittest.TestCase):
    def test_review_resume_corrupt_and_preservation(self):
        class FakeDetector:
            def __init__(self,*args,**kwargs):pass
            def detect(self,frame):
                value=int(frame[0,0,0])
                box={'box':[10,10,30,20],'score':.8,'classId':0}
                if value==1:return [box]
                if value==2:return [{**box,'score':.2}]
                if value==3:return [box,{**box,'box':[50,40,25,20]}]
                return []
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'input';source.mkdir();output=Path(tmp)/'out'
            for i in range(1,6):Image.new('RGB',(100,80),(i,i,i)).save(source/f'{i}.png')
            (source/'5.txt').write_text('0 0.5 0.5 0.2 0.2\n')
            (source/'broken.jpg').write_bytes(b'not an image')
            before={p.name:auto_label.sha(p) for p in source.iterdir()}
            argv=['auto_label','--source',str(source),'--output',str(output)]
            with patch.object(sys,'argv',argv),patch.object(auto_label,'DisplayDetector',FakeDetector),contextlib.redirect_stdout(io.StringIO()):
                auto_label.main()
                first=(output/'report.json').read_bytes()
                auto_label.main()
            self.assertEqual((output/'report.json').read_bytes(),first)
            report=json.loads(first)['summary']
            self.assertEqual(report['successfully_labeled'],1)
            self.assertEqual(report['no_detection'],1)
            self.assertEqual(report['skipped'],1)
            self.assertEqual(report['status_counts']['review_multiple'],1)
            self.assertEqual(report['status_counts']['review_low_confidence'],1)
            self.assertEqual(report['status_counts']['error'],1)
            self.assertEqual(len(list((output/'labels').glob('*.txt'))),1)
            self.assertEqual(before,{p.name:auto_label.sha(p) for p in source.iterdir()})

    def test_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'a.txt';auto_label.exclusive(path,b'original')
            with self.assertRaises(ValueError):auto_label.exclusive(path,b'changed')
            self.assertEqual(path.read_bytes(),b'original')


if __name__=='__main__':unittest.main()
