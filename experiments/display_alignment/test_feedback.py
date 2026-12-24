import contextlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import feedback


class FeedbackChecks(unittest.TestCase):
    def db(self):
        db=sqlite3.connect(':memory:');db.execute('CREATE TABLE decisions(image TEXT PRIMARY KEY,data TEXT)')
        feedback.initialize(db,{'model':'original.onnx','model_sha256':'original-hash'})
        self.addCleanup(db.close);return db

    def test_only_explicit_human_ground_truth(self):
        db=self.db()
        for status in ('approved','corrected','uncertain','no_display','skipped','pending'):
            data={'status':status,'reviewer_approved':True,'boundary_confirmed':True,'final_box':[1,1,3,2]}
            db.execute('INSERT INTO decisions VALUES (?,?)',(status,json.dumps(data)))
        db.execute('INSERT INTO decisions VALUES (?,?)',('not-confirmed',json.dumps({'status':'approved','reviewer_approved':True})))
        self.assertEqual(set(feedback.gold(db)),{'approved','corrected'})

    def test_promotion_rejects_box_regression_and_empty_holdout(self):
        def metrics(values,oversize=0,predictions=1):
            return feedback.quality([{'image':str(i),'iou':v,'oversize':oversize,'predictions':predictions} for i,v in enumerate(values)])
        old=metrics([.6,.6]);self.assertTrue(feedback.passes(old,metrics([.7,.7])))
        self.assertFalse(feedback.passes(old,metrics([.9,.4])))
        self.assertFalse(feedback.passes(old,metrics([.7,.7],oversize=1)))
        self.assertFalse(feedback.passes(old,metrics([.7,.7],predictions=2)))
        with self.assertRaises(ValueError):feedback.quality([])

    def test_promotion_cannot_replace_reviewed_decision(self):
        db=self.db();reviewed={'status':'uncertain','final_box':None}
        with db:db.execute('INSERT INTO decisions VALUES (?,?)',('reviewed.jpg',json.dumps(reviewed)))
        store=SimpleNamespace(db=db)
        model={'version':'v1','sha256':'new','promoted':True,'metrics':None}
        ds=[{'xyxy':[1,1,10,5],'score':.9,'classId':0}]
        records=[{'image':n,'detections':ds,'flags':['large_box_possible_gauge']} for n in ('reviewed.jpg','new.jpg')]
        feedback.activate(store,model,records,'promote','initial')
        self.assertEqual(json.loads(db.execute("SELECT data FROM decisions").fetchone()[0]),reviewed)
        self.assertEqual(db.execute('SELECT COUNT(*) FROM candidate_versions').fetchone()[0],1)
        row={'image':'new.jpg','detections':[],'inference_dimensions':[100,100]}
        self.assertEqual(feedback.candidate_row(db,row)['detections'],ds)
        initial={'version':'initial','sha256':'original-hash','promoted':True,'metrics':None}
        feedback.activate(store,initial,[],'rollback','v1')
        self.assertEqual(feedback.candidate_row(db,row)['detections'],[])
        self.assertEqual(db.execute('SELECT COUNT(*) FROM candidate_versions').fetchone()[0],1)
        self.assertEqual(db.execute('SELECT COUNT(*) FROM feedback_events').fetchone()[0],2)

    def test_flags_are_not_approvals(self):
        ds=[{'xyxy':[0,0,90,90],'score':.99}]
        self.assertIn('large_box_possible_gauge',feedback.flags(ds,[],100,100))
        self.assertIn('model_disagreement',feedback.flags(ds,[],100,100))

    def test_changed_gold_cancels_promotion(self):
        db=self.db();store=SimpleNamespace(db=db)
        model={'version':'v1','required_gold':{'missing.jpg':'old-signature'}}
        with self.assertRaises(ValueError):feedback.activate(store,model,[],'promote','initial')
        self.assertEqual(feedback.active(db)['version'],'initial')

    def test_empty_dry_run_does_not_write_or_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=self.db();store=SimpleNamespace(db=db,folder=Path(tmp))
            args=SimpleNamespace(trainable=None,min_approved=50,batch_new=20,dry_run=True)
            with patch.object(feedback,'hardware',return_value={'device':'cpu','batch':1}),contextlib.redirect_stdout(io.StringIO()) as output:
                feedback.cycle(store,args)
            result=json.loads(output.getvalue());self.assertFalse(result['training_started'])
            self.assertEqual(result['approved_examples'],0);self.assertTrue(result['blockers'])
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_frozen_holdout_cannot_be_silently_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            approved={'a':{'final_box':[1,1,5,4],'source_sha256':'a'}}
            split={'assignments':{'a':'holdout'}}
            feedback.freeze_holdout(None,Path(tmp),split,approved)
            approved['a']['final_box']=[1,1,6,4]
            with self.assertRaises(ValueError):feedback.freeze_holdout(None,Path(tmp),split,approved)


if __name__=='__main__':unittest.main()
