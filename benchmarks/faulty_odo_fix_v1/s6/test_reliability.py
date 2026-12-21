import unittest
from parsers.odometer import parse_odometer


def token(text, x=10, y=10, w=100, h=20):
    return dict(text=text, confidence=.98, box=[[x,y],[x+w,y],[x+w,y+h],[x,y+h]])


class Reliability(unittest.TestCase):
    def test_label_row(self):
        d = [token("ODO", w=30), token("561", y=36), token("285479", x=62)]
        self.assertEqual(parse_odometer(d)["odometer"]["value"], 285479)

    def test_cluster_noise(self):
        for t in ("708090", "90100", "MINDA 924661", "GEAR 3012", "TRIP A 2187"):
            self.assertIsNone(parse_odometer([token(t)])["odometer"], t)

    def test_compact_label(self):
        self.assertEqual(parse_odometer([token("ODO607080km")])["odometer"]["value"], 607080)

    def test_repeated_total_beats_short_fragment(self):
        from analysis.reliability import Trial, choose
        trials = []
        for i, text in enumerate(("53971", "53971", "5371")):
            d = [token(text)]
            evidence = {}
            fields = parse_odometer(d, evidence=evidence)
            trials.append(Trial(text, "full", d, fields, evidence, i))
        self.assertEqual(choose(trials).value, 53971)

    def test_unrelated_crop_rejected(self):
        import numpy as np
        from types import SimpleNamespace
        from analysis.reliability import Trial, region_trials
        d = [token("38274")]
        e = {}
        trials = [Trial("a", "full", d, parse_odometer(d, evidence=e), e, 0)]
        region_trials(trials, lambda i: np.zeros((50,150,3), np.uint8),
                      lambda imgs: SimpleNamespace(txts=["97579"]*len(imgs), scores=[1]*len(imgs)))
        self.assertEqual(len(trials), 1)

    def test_lcd_surrounded_by_ticks(self):
        import numpy as np
        a = np.full((60, 180, 3), 190, np.uint8)
        a[10:30,10:110:5] = 70
        d = [token("135678"), token("20"), token("30"), token("40")]
        self.assertNotIn("decimalStatus", parse_odometer(d, image=a)["odometer"])

    def test_uniform_window_is_not_a_tenths_cue(self):
        from analysis.reliability import contrasting_cell
        import numpy as np
        self.assertFalse(contrasting_cell(np.full((64, 224, 3), 180, np.uint8)))

    def test_confidence_requires_context(self):
        from analysis.reliability import Trial, validate
        for text, review in [("23457", True), ("ODO 23457 km", False)]:
            d = [token(text)]
            e = {}
            t = Trial("original", "full", d, parse_odometer(d, evidence=e), e, 0)
            validate(t, [t, t])
            self.assertEqual(t.odo.get("requiresReview", False), review)
            self.assertEqual(len(e["dimensions"]), 6)

    def test_clock_conflict_blocks_satisfaction(self):
        from analysis.reliability import Trial, validate
        d = [token("1237"), token("12:37", y=70)]
        e = {}
        t = Trial("original", "full", d, parse_odometer(d, evidence=e), e, 0)
        validate(t, [t])
        self.assertEqual(t.odo["level"], "low")
        self.assertTrue(t.odo["requiresReview"])

    def test_no_wheel_guess_on_uniform_crop(self):
        import numpy as np
        from analysis.reliability import Trial, retry_short_drum
        d = [token("42851"), token("20"), token("30"), token("40")]
        e = {}
        t = Trial("original", "full", d, parse_odometer(d, evidence=e), e, 0)
        retry_short_drum(t, [t], lambda i: np.zeros((80,180,3), np.uint8), self.fail)

    def test_same_geometry_is_one_vote(self):
        from analysis.reliability import Trial, validate
        trials = []
        for family in ("full", "adaptive"):
            d = [token("234571 km")]
            e = {}
            trials.append(Trial(family, family, d, parse_odometer(d, evidence=e), e, 0))
        validate(trials[0], trials)
        self.assertLess(trials[0].evidence["dimensions"]["consistency"], .90)
        self.assertTrue(trials[0].odo["requiresReview"])
