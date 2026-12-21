"""Evidence aggregation for legacy dashboard reads. No public response fields."""
from dataclasses import dataclass
import cv2
from analysis.dashboard import geometry
from analog_deskew import estimate_drum_tilt_angle, rotate_bound, enhance_analog_crop
from parsers.odometer import parse_odometer


@dataclass
class Trial:
    name: str
    family: str
    detections: list
    fields: dict
    evidence: dict
    orientation: int

    @property
    def odo(self):
        return self.fields.get("odometer") or {}

    @property
    def value(self):
        return self.odo.get("value")

    @property
    def pick(self):
        return self.evidence.get("pick") or {}

    def strength(self):
        c = self.pick
        if not c:
            return -1
        _, _, w, h = geometry(c)
        label = c["from_odo_box"] or bool(self.evidence["labels"])
        return (self.odo["ocrConfidence"] + .32 * label + .18 * c["has_unit"]
                + .24 * (5 <= c["digits"] <= 6) + .12 * (w > 1.5*h)
                + .32 * bool(c.get("analog_tenths"))
                - .32 * c["suspected_noisy"] - .45 * c["suspected_clipped"]
                - .13 * (c["decimal_status"] == "ambiguous"))


def choose(trials):
    def score(t):
        if t.value is None:
            return (-1, len(t.fields.get("trip") or {}), len(t.detections))
        matches = [u for u in trials if u.value == t.value]
        independent = len({u.family for u in matches}) > 1
        repeated = len({u.orientation for u in matches}) > 1
        return (t.strength() + .23 * independent + .11 * repeated,
                t.odo["confidence"], len(t.detections))
    return max(trials, key=score)


def read_dashboard(img, ocr, enhance, lighting):
    trials = []
    rotations = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180]

    def oriented(index):
        return cv2.rotate(img, rotations[index]) if index else img

    def add(name, family, index, raw, processed=None):
        evidence = {}
        det = ocr(raw if processed is None else processed)
        fields = parse_odometer(det, image=raw, evidence=evidence)
        trials.append(Trial(name, family, det, fields, evidence, index))

    for i, name in enumerate(("original", "rotated_90_cw", "rotated_90_ccw", "rotated_180")):
        add(name, "full", i, oriented(i))
        t = trials[-1]
        if t.odo.get("level") == "high" and (t.pick.get("from_odo_box") or t.pick.get("analog_tenths")):
            break
        if i >= 1 and t.value is not None and t.pick["digits"] >= 5 and any(
                u.value == t.value for u in trials[:-1]) and not t.pick["requires_review"]:
            break

    best = choose(trials)
    i = best.orientation
    raw = oriented(i)
    if best.odo.get("level") != "high" or best.strength() < 1.4:
        add(best.name + ("_night_lift" if lighting == "night" else "_day_glare"),
            "adaptive", i, raw, enhance(raw, lighting))
        best = choose(trials)
        if best.odo.get("level") != "high" or best.strength() < 1.3:
            h, w = raw.shape[:2]
            crop = raw[int(.15*h):int(.85*h), int(.15*w):int(.85*w)]
            if min(crop.shape[:2]) >= 24:
                angle = estimate_drum_tilt_angle(crop) or 0.
                crop = rotate_bound(crop, angle)
                processed = enhance_analog_crop(crop)
                scale = 1.75
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                add(f"{best.name}_analog_deskew_{angle:g}deg", "deskew", i, crop,
                    processed)
    best = choose(trials)
    return best.detections, best.fields, best.name

