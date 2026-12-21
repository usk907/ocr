"""HTTP contract regressions; no external network or model inference required."""
import unittest
import urllib.error
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
import server_config


class ServiceContractTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        _, encoded = cv2.imencode('.png', np.zeros((32, 32, 3), dtype=np.uint8))
        self.image = encoded.tobytes()

    def test_config_routes_and_dependencies(self):
        self.assertEqual((server_config.OCR_HOST, server_config.OCR_PORT, server_config.OCR_API_KEY),
                         ('127.0.0.1', 8002, ''))
        self.assertIs(main.verify_api_key, server_config.verify_api_key)
        for path in ('/analyze', '/v2/analyze'):
            routes = [r for r in main.app.routes if getattr(r, 'path', None) == path and 'POST' in getattr(r, 'methods', ())]
            self.assertEqual(len(routes), 1)
            self.assertIn(server_config.verify_api_key, [d.call for d in routes[0].dependant.dependencies])
        with TestClient(main.app) as client:
            response = client.get('/health')
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()['status'], 'ok')
        main.app.dependency_overrides[server_config.verify_api_key] = self.deny
        try:
            for path in ('/analyze', '/v2/analyze', '/api/bill-ocr', '/api/bill-ocr-url'):
                self.assertEqual(self.client.post(path).status_code, 401)
        finally:
            main.app.dependency_overrides.clear()

    @staticmethod
    def deny():
        raise HTTPException(status_code=401, detail='Invalid or missing X-API-Key')

    def test_spring_json_and_compact_response(self):
        analyzer = main.registry.get('dashboard')
        candidate = {'field': 'odometer', 'value': 12345, 'confidence': .95}
        result = {
            'status': 'SUCCESS', 'schemaVersion': 'internal',
            'extractedData': {'odometer': candidate},
            'candidateParameters': [candidate, dict(candidate),
                                    {'field': 'speed', 'value': 20, 'confidence': .8},
                                    {'field': 'speed', 'value': 20, 'confidence': .7}],
        }
        with patch.object(main, 'fetch_image_from_url', return_value=self.image), \
             patch.object(analyzer, 'analyze', return_value=result):
            response = self.client.post('/v2/analyze', json={
                'url': 'https://example.com/dashboard.png', 'analysis_type': 'dashboard',
            })
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIs(body['redoRequired'], False)
        self.assertIsInstance(body['extractedData'], dict)
        self.assertEqual(body['extractedData']['odometer']['value'], 12345)
        self.assertEqual(body['extractedData']['odometer']['level'], 'high')
        self.assertIs(body['extractedData']['odometer']['requiresReview'], False)
        fields = [item['field'] for item in body['candidateParameters']]
        self.assertEqual(len(fields), len(set(fields)))
        self.assertTrue(all('level' in item for item in body['candidateParameters']))
        self.assertNotIn('schemaVersion', body)
        self.assertNotIn('parameters', body)

    def test_invalid_and_unreachable_urls(self):
        for endpoint in ('/analyze', '/v2/analyze'):
            for url in ('not-a-url', 'https://', 'http://[broken', 'file:///C:/private', 'data:text/plain,bad'):
                with self.subTest(endpoint=endpoint, url=url):
                    response = self.client.post(endpoint, json={'url': url})
                    self.assertEqual(response.status_code, 400)
            with patch.object(main, '_validate_image_url'), patch.object(main._image_url_opener, 'open', side_effect=urllib.error.URLError('unreachable')):
                response = self.client.post(endpoint, json={'url': 'https://example.com/missing.png'})
            self.assertEqual(response.status_code, 400)

    def test_invalid_json_fields_and_analysis_type(self):
        for payload in ([], None, {'url': 123}, {'url': None}):
            self.assertEqual(self.client.post('/v2/analyze', json=payload).status_code, 400)
        for analysis_type in (None, [], {}, 123, '', 'other'):
            with patch.object(main, 'fetch_image_from_url', return_value=self.image):
                response = self.client.post('/v2/analyze', json={
                    'url': 'https://example.com/a.png', 'analysis_type': analysis_type,
                })
            self.assertEqual(response.status_code, 422)

    def test_empty_corrupt_and_oversized_remote_content(self):
        for content, expected in ((b'', 400), (b'not an image', 400), (b'x' * (20 * 1024 * 1024 + 1), 413)):
            with patch.object(main, '_validate_image_url'), patch.object(main._image_url_opener, 'open') as open_url:
                remote = open_url.return_value.__enter__.return_value
                remote.status = 200
                remote.read.return_value = content
                response = self.client.post('/v2/analyze', json={'url': 'https://example.com/a.png'})
            self.assertEqual(response.status_code, expected)
            remote.read.assert_called_once_with(20 * 1024 * 1024 + 1)

    def test_configured_auth_and_private_downloads(self):
        with patch.object(server_config, 'OCR_API_KEY', 'fixture-key'):
            for endpoint in ('/analyze', '/v2/analyze', '/api/bill-ocr', '/api/bill-ocr-url'):
                self.assertEqual(self.client.post(endpoint).status_code, 401)
                self.assertNotEqual(self.client.post(endpoint, headers={'X-API-Key': 'fixture-key'}).status_code, 401)
        with patch.object(main, 'OCR_ALLOWED_IMAGE_HOSTS', frozenset({'allowed.example'})):
            self.assertEqual(self.client.post('/analyze', json={'url': 'https://blocked.example/a'}).status_code, 400)
            with patch.object(main.socket, 'getaddrinfo', return_value=[(0, 0, 0, '', ('127.0.0.1', 443))]):
                self.assertEqual(self.client.post('/analyze', json={'url': 'https://allowed.example/a'}).status_code, 400)

    def test_oversized_decoded_dimensions(self):
        with patch('analysis.service_runtime.Image.open') as image_open:
            image_open.return_value.__enter__.return_value.size = (10000, 10000)
            for endpoint in ('/analyze', '/v2/analyze'):
                self.assertEqual(self.client.post(endpoint, files={'file': ('large.png', self.image)}).status_code, 413)

    def test_content_length_limit_and_request_identifier(self):
        response = self.client.post('/analyze', headers={'Content-Length': str(22 * 1024 * 1024)}, content=b'')
        self.assertEqual(response.status_code, 413)
        self.assertEqual(len(response.headers['x-request-id']), 32)

    def test_real_pipeline_empty_readings_contract(self):
        analyzer = main.registry.get('dashboard')
        with patch.object(analyzer.engine, 'recognize', return_value=[]), \
             patch.object(analyzer, 'detector', None):
            response = self.client.post('/v2/analyze', files={'file': ('blank.png', self.image)})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIs(body['redoRequired'], True)
        self.assertEqual(body['extractedData'], {})
        self.assertEqual(body['candidateParameters'], [])


if __name__ == '__main__':
    unittest.main()
