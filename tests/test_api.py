import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
import cv2
import numpy as np
import main


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.client = TestClient(main.app)

    def test_validation(self):
        self.assertEqual(self.client.post('/v2/analyze').status_code, 400)
        self.assertEqual(self.client.post('/v2/analyze', files={'file': ('x.jpg', b'')}).status_code, 400)
        self.assertEqual(self.client.post('/v2/analyze', files={'file': ('x.jpg', b'bad')}).status_code, 400)
        self.assertEqual(self.client.post('/v2/analyze', files={'file': ('x.jpg', b'bad')}, data={'analysis_type': 'other'}).status_code, 422)

    def test_multipart_dispatch(self):
        _, data = cv2.imencode('.png', np.zeros((20,20,3), dtype=np.uint8))
        analyzer = main.registry.get('dashboard')
        with patch.object(analyzer, 'analyze', return_value={'status': 'REDO', 'parameters': {}, 'message': 'Redo required'}):
            result = self.client.post('/v2/analyze', files={'file': ('x.png', data.tobytes())})
        self.assertEqual(result.status_code, 200)
        body = result.json()
        self.assertEqual(body['extractedData'], {})
        self.assertNotIn('parameters', body)
        self.assertEqual(body['image'], 'x.png')
        self.assertNotIn('imageUrl', body)
        keys = list(body.keys())
        self.assertEqual(keys[keys.index('message') + 1], 'image')

    def test_legacy_health(self):
        self.assertEqual(self.client.get('/health').json()['supportedDocTypes'], ['odometer'])

    def test_legacy_response_compatibility(self):
        _, data = cv2.imencode('.png', np.zeros((20,20,3), dtype=np.uint8))
        extracted = {'odometer': {'value': 12345, 'confidence': .99, 'level': 'high'}, 'trip': None, 'unit': {'value': 'km'}, '_clipped': False}
        with patch.object(main, 'run_best_pass', return_value=([], extracted, 'original')):
            response = self.client.post('/analyze', files={'file': ('x.png', data.tobytes())}).json()
        self.assertEqual(response['status'], 'success')
        self.assertEqual(response['extractedData']['odometer']['value'], 12345)
        self.assertFalse(response['extractedData']['odometer']['requiresReview'])
        self.assertFalse(response['redoRequired'])
        self.assertTrue(response['odometerAccepted'])
        self.assertEqual(response['image'], 'x.png')
        self.assertNotIn('imageUrl', response)
        keys = list(response.keys())
        self.assertEqual(keys[keys.index('message') + 1], 'image')

    def test_v1_high_confidence_tripA_and_tripB_skip_redo(self):
        _, data = cv2.imencode('.png', np.zeros((20,20,3), dtype=np.uint8))
        for raw_key, norm_key in (('trip_a', 'tripA'), ('trip_b', 'tripB')):
            extracted = {
                'odometer': None,
                'trip': {'value': 14.2, 'confidence': .94, 'level': 'high'},
                raw_key: {'value': 14.2, 'confidence': .94, 'level': 'high'},
                'unit': {'value': None, 'confidence': None, 'level': 'default'},
                '_clipped': False,
            }
            with patch.object(main, 'run_best_pass', return_value=([], extracted, 'original')):
                response = self.client.post('/analyze', files={'file': ('x.png', data.tobytes())}).json()
            self.assertEqual(response['status'], 'success')
            self.assertFalse(response['redoRequired'])
            self.assertEqual(response['extractedData'][norm_key]['value'], 14.2)
            self.assertFalse(response['extractedData'][norm_key]['requiresReview'])
            self.assertFalse(response['odometerAccepted'])
            self.assertEqual(response['odometerDecision']['state'], 'retake')

    def test_v1_high_confidence_conflict_keeps_redo(self):
        _, data = cv2.imencode('.png', np.zeros((20,20,3), dtype=np.uint8))
        extracted = {
            'odometer': {'value': 12345, 'confidence': .95, 'level': 'high', 'hasConflict': True},
            'trip': None,
            '_clipped': False,
        }
        with patch.object(main, 'run_best_pass', return_value=([], extracted, 'original')):
            response = self.client.post('/analyze', files={'file': ('x.png', data.tobytes())}).json()
        self.assertEqual(response['status'], 'redo')
        self.assertTrue(response['redoRequired'])
        self.assertIsNone(response['extractedData']['odometer'])

    def test_v2_public_normalizes_tripA_and_tripB(self):
        _, data = cv2.imencode('.png', np.zeros((20,20,3), dtype=np.uint8))
        analyzer = main.registry.get('dashboard')
        mock_result = {
            'status': 'SUCCESS',
            'redoRequired': False,
            'candidateParameters': [
                {'field': 'trip_a', 'value': 12.3, 'digits': '12.3', 'unit': None, 'confidence': 0.94, 'level': 'high', 'requiresReview': False},
            ],
            'extractedData': {
                'trip_a': {'field': 'trip_a', 'value': 12.3, 'digits': '12.3', 'unit': None, 'confidence': 0.94, 'level': 'high', 'requiresReview': False},
            },
            'allDetectedData': [],
        }
        with patch.object(analyzer, 'analyze', return_value=mock_result):
            response = self.client.post('/v2/analyze', files={'file': ('x.png', data.tobytes())}).json()
        self.assertEqual(response['status'], 'SUCCESS')
        self.assertNotIn('schemaVersion', response)
        self.assertFalse(response['redoRequired'])
        self.assertIn('tripA', response['extractedData'])
        self.assertEqual(response['extractedData']['tripA']['field'], 'tripA')
        self.assertFalse(response['extractedData']['tripA']['requiresReview'])
        self.assertEqual(response['candidateParameters'][0]['field'], 'tripA')

    def test_v1_json_url_body_and_aliases(self):
        _, data = cv2.imencode('.png', np.zeros((20, 20, 3), dtype=np.uint8))
        raw_bytes = data.tobytes()
        extracted = {'odometer': {'value': 55123, 'confidence': .97, 'level': 'high'}, 'trip': None, 'unit': {'value': 'km'}, '_clipped': False}
        for payload in (
            {'url': 'https://example.com/odo.jpg'},
            {'image_url': 'https://example.com/odo.jpg', 'doc_type': 'odometer'},
            {'imageUrl': 'https://example.com/odo.jpg'},
        ):
            with patch.object(main, 'fetch_image_from_url', return_value=raw_bytes) as mock_fetch, \
                 patch.object(main, 'run_best_pass', return_value=([], dict(extracted), 'original')):
                res = self.client.post('/analyze', json=payload)
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body['status'], 'success')
            self.assertEqual(body['extractedData']['odometer']['value'], 55123)
            self.assertEqual(body['imageUrl'], 'https://example.com/odo.jpg')
            mock_fetch.assert_called_once_with('https://example.com/odo.jpg')

    def test_v2_json_url_body_and_aliases(self):
        _, data = cv2.imencode('.png', np.zeros((20, 20, 3), dtype=np.uint8))
        raw_bytes = data.tobytes()
        analyzer = main.registry.get('dashboard')
        mock_result = {
            'status': 'SUCCESS',
            'redoRequired': False,
            'candidateParameters': [],
            'extractedData': {'odometer': {'field': 'odometer', 'value': 88000, 'digits': '88000', 'unit': None, 'confidence': 0.95, 'level': 'high', 'requiresReview': False}},
            'allDetectedData': [],
        }
        for payload in (
            {'url': 'https://example.com/v2.jpg'},
            {'image_url': 'https://example.com/v2.jpg'},
            {'imageUrl': 'https://example.com/v2.jpg', 'doc_type': 'odometer'},
        ):
            with patch.object(main, 'fetch_image_from_url', return_value=raw_bytes) as mock_fetch, \
                 patch.object(analyzer, 'analyze', return_value=mock_result):
                res = self.client.post('/v2/analyze', json=payload)
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertNotIn('schemaVersion', body)
            self.assertEqual(body['status'], 'SUCCESS')
            self.assertEqual(body['extractedData']['odometer']['value'], 88000)
            self.assertEqual(body['imageUrl'], 'https://example.com/v2.jpg')
            self.assertNotIn('image', body)
            keys = list(body.keys())
            self.assertEqual(keys[keys.index('message') + 1], 'imageUrl')
            mock_fetch.assert_called_once_with('https://example.com/v2.jpg')

    def test_json_validation_errors(self):
        for endpoint in ('/analyze', '/v2/analyze'):
            bad_json = self.client.post(endpoint, content=b'{not valid json', headers={'Content-Type': 'application/json'})
            self.assertEqual(bad_json.status_code, 400)
            for payload in ({}, {'url': ''}, {'url': '   '}, {'doc_type': 'odometer'}):
                res = self.client.post(endpoint, json=payload)
                self.assertEqual(res.status_code, 400)

    def test_v1_multipart_image_url_preserved(self):
        _, data = cv2.imencode('.png', np.zeros((20, 20, 3), dtype=np.uint8))
        extracted = {'odometer': {'value': 12345, 'confidence': .96, 'level': 'high'}, 'trip': None, 'unit': {'value': 'km'}, '_clipped': False}
        for field_name in ('url', 'image_url'):
            with patch.object(main, 'fetch_image_from_url', return_value=data.tobytes()) as mock_fetch, \
                 patch.object(main, 'run_best_pass', return_value=([], dict(extracted), 'original')):
                res = self.client.post('/analyze', data={field_name: 'https://example.com/form.jpg', 'doc_type': 'odometer'})
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body['imageUrl'], 'https://example.com/form.jpg')
            self.assertNotIn('image', body)
            keys = list(body.keys())
            self.assertEqual(keys[keys.index('message') + 1], 'imageUrl')
            mock_fetch.assert_called_once_with('https://example.com/form.jpg')

    def test_v2_form_data_url_returns_imageUrl(self):
        _, data = cv2.imencode('.png', np.zeros((20, 20, 3), dtype=np.uint8))
        analyzer = main.registry.get('dashboard')
        mock_result = {
            'status': 'SUCCESS',
            'redoRequired': False,
            'candidateParameters': [],
            'extractedData': {'odometer': {'field': 'odometer', 'value': 77000, 'digits': '77000', 'unit': None, 'confidence': 0.95, 'level': 'high', 'requiresReview': False}},
            'allDetectedData': [],
            'message': 'Dashboard data extracted successfully.',
        }
        for field_name in ('url', 'image_url'):
            with patch.object(main, 'fetch_image_from_url', return_value=data.tobytes()) as mock_fetch, \
                 patch.object(analyzer, 'analyze', return_value=dict(mock_result)):
                res = self.client.post('/v2/analyze', data={field_name: 'https://example.com/form_v2.jpg'})
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body['imageUrl'], 'https://example.com/form_v2.jpg')
            self.assertNotIn('image', body)
            keys = list(body.keys())
            self.assertEqual(keys[keys.index('message') + 1], 'imageUrl')
            mock_fetch.assert_called_once_with('https://example.com/form_v2.jpg')

    def test_neither_or_both_image_and_url_returns_400(self):
        _, data = cv2.imencode('.png', np.zeros((20, 20, 3), dtype=np.uint8))
        raw_bytes = data.tobytes()
        for endpoint in ('/analyze', '/v2/analyze'):
            # Neither file nor url
            res_neither = self.client.post(endpoint)
            self.assertEqual(res_neither.status_code, 400)
            # Both file and url / image_url
            for url_field in ('url', 'image_url'):
                res_both = self.client.post(
                    endpoint,
                    files={'file': ('x.png', raw_bytes)},
                    data={url_field: 'https://example.com/both.jpg'},
                )
                self.assertEqual(res_both.status_code, 400)


if __name__ == '__main__': unittest.main()
