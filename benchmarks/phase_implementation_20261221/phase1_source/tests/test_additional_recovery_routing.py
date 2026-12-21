import os
import unittest
from unittest.mock import patch

import numpy as np

from analysis.additional_recovery.display_type import DisplayType, classify_odometer_display


class DisplayRoutingTests(unittest.TestCase):
    def test_empty_or_unlocalized_window_is_unknown(self):
        self.assertEqual(classify_odometer_display(np.zeros((100, 100, 3), np.uint8), [], {}), DisplayType.UNKNOWN)

    def test_decimal_wheel_evidence_routes_mechanical(self):
        image = np.zeros((100, 160, 3), np.uint8)
        dets = [{"text": "390094", "confidence": .9, "box": [[10, 30], [150, 30], [150, 70], [10, 70]]}]
        ext = {"odometer": {"decimalStatus": "decimal", "decimalPlacementConfidence": .91}}
        self.assertEqual(classify_odometer_display(image, dets, ext), DisplayType.MECHANICAL)

    def test_analog_cluster_does_not_force_mechanical(self):
        image = np.full((100, 220, 3), 35, np.uint8)
        # A broad, smooth, localized LCD token window: cluster geometry is irrelevant.
        dets = [{"text": "144969", "confidence": .98, "box": [[20, 35], [200, 35], [200, 65], [20, 65]]}]
        self.assertEqual(classify_odometer_display(image, dets, {}), DisplayType.DIGITAL)


if __name__ == "__main__":
    unittest.main()
