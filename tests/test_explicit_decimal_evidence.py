import unittest

from analysis.validation import _decimal_marker_observations


class ExplicitDecimalEvidenceTests(unittest.TestCase):
    def test_only_explicit_decimal_markers_with_original_boxes_are_forwarded(self):
        box = [[1, 2], [3, 2], [3, 4], [1, 4]]
        raw = [
            {'text': '.', 'originalBox': box},
            {'text': '1/10', 'originalBox': box},
            {'text': '0.1', 'originalBox': box},
            {'text': '123456', 'originalBox': box},
            {'text': ',', 'box': box},
        ]
        result = _decimal_marker_observations(raw)
        self.assertEqual([x['text'] for x in result], ['.', '1/10', '0.1'])
        self.assertTrue(all(x['box'] == box for x in result))

    def test_marker_match_is_case_and_whitespace_normalized(self):
        box = [[0, 0], [1, 0], [1, 1], [0, 1]]
        self.assertEqual(_decimal_marker_observations([{'text': ' 1/10 ', 'originalBox': box}])[0]['text'], '1/10')


if __name__ == '__main__':
    unittest.main()
