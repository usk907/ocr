import unittest
import numpy as np
from analysis.reliability import Trial, _trial_provenance

class TrialProvenanceTests(unittest.TestCase):
    def test_legacy_constructor_remains_compatible(self):
        t = Trial('legacy', 'full', [], {}, {}, 0)
        self.assertIsNone(t.provenance)

    def test_provenance_dimensions_and_parent(self):
        p = _trial_provenance('adaptive:0', 'orientation:0', np.zeros((20, 30, 3)), 0, 'clahe')
        self.assertEqual(p['frame_id'], 'adaptive:0')
        self.assertEqual(p['parent_frame_id'], 'orientation:0')
        self.assertEqual(p['image_dimensions'], {'height': 20, 'width': 30})
        self.assertTrue(p['available'])
        self.assertNotIn('image', p)

    def test_orientation_and_unknown_transform_are_explicit(self):
        p = _trial_provenance('cw', 'source', np.zeros((30, 20, 3)), 1, 'original',
                              transformations={'type': 'rotation', 'matrix_status': 'not_retained'})
        self.assertEqual(p['orientation'], 1)
        self.assertIsNone(p['crop_bounds'])
        self.assertEqual(p['transformations']['matrix_status'], 'not_retained')

    def test_missing_frame_is_safe(self):
        p = _trial_provenance('unknown', None, None, None, 'unknown')
        self.assertFalse(p['available'])
        self.assertIsNone(p['image_dimensions'])
        self.assertIsNone(p['orientation'])

if __name__ == '__main__': unittest.main()
