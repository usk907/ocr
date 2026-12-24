"""Reviewer tests with isolated fixtures; no real ground-truth rows changed."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import verified_200_reviewer as reviewer
import verified_200_dataset as dataset


class Verified200ReviewTests(unittest.TestCase):
    def test_explicit_approval_preserves_digits_and_is_hash_bound(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            out=Path(temp);img=out/'meter.jpg';cv2.imwrite(str(img),np.zeros((30,60,3),np.uint8));digest=hashlib.sha256(img.read_bytes()).hexdigest()
            row={'id':digest[:16],'image':'meter.jpg','image_path':str(img.relative_to(ROOT)),'sha256':digest,'split':'test','odometer_type':'analog_odometer','selection_stratum':'mechanical','exact_mileage':None,'ground_truth_source':None,'review_status':'needs_review','approved':False,'reviewer':None,'reviewed_at':None,'notes':'','ocr_proposal':'5977.6','confidence':None,'evidence':None,'crop_path':None,'ocr_complete':True}
            dataset.atomic_json(out/'annotations.json',[row])
            with patch.object(reviewer,'OUT',out),patch.object(dataset,'OUT',out),TestClient(reviewer.app) as client:
                payload={'sha256':digest,'reviewer':'fixture-reviewer','status':'human_verified','exact_mileage':'05977.6','odometer_type':'analog_odometer','explicitly_approved':False}
                url='/api/save/'+row['id'];self.assertEqual(client.post(url,json=payload).status_code,400)
                payload['explicitly_approved']=True;payload['sha256']='incorrect';self.assertEqual(client.post(url,json=payload).status_code,409)
                payload['sha256']=digest;payload['exact_mileage']='05?77.6';self.assertEqual(client.post(url,json=payload).status_code,400)
                payload['exact_mileage']='05977.6';self.assertEqual(client.post(url,json=payload).status_code,200)
                saved=json.loads((out/'annotations.json').read_text(encoding='utf8'))[0]
                self.assertEqual(saved['exact_mileage'],'05977.6');self.assertTrue(saved['approved']);self.assertEqual(saved['reviewer'],'fixture-reviewer')
                exported=json.loads((out/'verified_benchmark.json').read_text(encoding='utf8'));self.assertEqual(len(exported),1)
                payload['status']='needs_review';self.assertEqual(client.post(url,json=payload).status_code,200)
                self.assertEqual(json.loads((out/'verified_benchmark.json').read_text(encoding='utf8')),[])
                saved=json.loads((out/'annotations.json').read_text(encoding='utf8'))[0];self.assertIsNone(saved['exact_mileage']);self.assertEqual(saved['draft_mileage'],'05977.6');self.assertEqual(len(saved['review_history']),2)
                crop_payload={'sha256':digest,'reviewer':'fixture-reviewer','normalized_bounds':[.1,.1,.9,.9]}
                self.assertEqual(client.post('/api/crop/'+row['id'],json=crop_payload).status_code,200)
                self.assertEqual(client.get('/api/crop/'+row['id']).status_code,200)

if __name__=='__main__':unittest.main()
