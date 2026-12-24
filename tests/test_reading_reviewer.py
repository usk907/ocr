"""Manual reviewer preserves exact strings and rejects ambiguous verified inputs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from scripts import reading_reviewer


class ReadingReviewerTests(unittest.TestCase):
    def test_verified_reading_requires_numeric_string_and_preserves_zeros(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'queue.json'
            state={'queue_path':path,'items':[{'image':'fixture.jpg','verified':False,'status':'pending','reading':''}]}
            with patch.object(reading_reviewer,'_STATE',state), TestClient(reading_reviewer.app) as client:
                payload={'index':0,'category':'analog_odometer','reading':'05?77.6','status':'verified'}
                self.assertEqual(client.post('/api/save',json=payload).status_code,400)
                self.assertFalse(path.exists())
                payload['reading']='05977.6'
                response=client.post('/api/save',json=payload)
                self.assertEqual(response.status_code,200)
                saved=json.loads(path.read_text(encoding='utf8'))[0]
                self.assertEqual(saved['reading'],'05977.6')
                self.assertTrue(saved['verified'])
                self.assertEqual(saved['annotation_source'],'manual')


if __name__=='__main__': unittest.main()
