import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from box_review import ReviewStore, sha, checked_box


class ReviewChecks(unittest.TestCase):
    def test_human_decisions_resume_audit_and_retraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir();run=root/'predictions';run.mkdir()
            image=source/'image.jpg';Image.new('RGB',(200,100),'gray').save(image)
            row={'image':image.name,'sha256':sha(image),'inference_dimensions':[200,100],
                 'status':'review_multiple','detections':[{'xyxy':[10,10,190,90],'score':.9,'classId':0}]}
            (run/'config.json').write_text(json.dumps({'source':str(source)}))
            (run/'report.json').write_text(json.dumps({'images':[row]}))
            before={str(p):sha(p) for p in (image,run/'report.json',run/'config.json')}
            store=ReviewStore(run)
            with self.assertRaises(ValueError):store.save(row,[10,10,190,90],'approved','human','',False)
            with self.assertRaises(ValueError):store.save(row,[10,10,190,90],'approved','','',True)
            self.assertEqual(store.counts()['reviewed'],0)
            result=store.save(row,[10,10,190,90],'approved','human','confirmed',True)
            self.assertEqual(result['status'],'approved')
            label=store.folder/'labels/image.txt'
            self.assertEqual(label.read_text().split()[0],'0')
            result=store.save(row,[70,40,130,55],'approved','human','tightened',True)
            self.assertEqual(result['status'],'corrected')
            nums=list(map(float,label.read_text().split()[1:]));self.assertEqual(nums,[.5,.475,.3,.15])
            store.db.close();store=ReviewStore(run)
            self.assertEqual(store.counts()['corrected'],1)
            self.assertEqual(len(list(store.db.execute('SELECT * FROM audit'))),2)
            store.save(row,None,'uncertain','human','glare')
            self.assertFalse(label.exists())
            self.assertTrue(list((store.folder/'backups').rglob('image.txt')))
            store.save(row,None,'no_display','human','no odometer')
            self.assertEqual(store.counts()['no_display'],1)
            self.assertEqual(store.counts()['remaining'],0)
            self.assertEqual(before,{str(p):sha(p) for p in (image,run/'report.json',run/'config.json')})
            image.write_bytes(b'changed')
            with self.assertRaises(ValueError):store.save(row,None,'uncertain','human','')
            store.db.close()

    def test_invalid_boxes(self):
        for box in ([0,0,0,10],[-1,0,20,10],[0,0,201,10],[0,0,float('nan'),10]):
            with self.assertRaises(ValueError):checked_box(box,200,100)


if __name__=='__main__':unittest.main()
