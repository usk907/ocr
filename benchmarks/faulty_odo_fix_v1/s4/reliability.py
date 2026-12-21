"""Evidence aggregation for legacy dashboard reads. No public response fields."""
from dataclasses import dataclass
import cv2
import re
import numpy as np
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
                + .10 * (self.family == "adaptive" and c.get("analog_tenths", False))
                + .15 * (self.family == "region" and c["digits"] == 6)
                + .13 * (self.evidence["dial"] and c["digits"] == 6 and not c.get("analog_tenths"))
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


def windows(trial):
    """Padded numeric lines and drum windows immediately above a km marker."""
    if trial.evidence["dial"]:
        for d in trial.detections:
            if d["text"].lower().strip() == "km":
                x, y, w, h = geometry(d)
                yield x-2.1*w, y-1.7*h, 5.35*w, 2*h, True
    c = trial.pick
    if c:
        x, y, w, h = geometry(c)
        if w > 1.5*h:
            pad = w * .12
            right = w * .44 if trial.evidence["dial"] and c["digits"] < 6 else pad
            yield x+(right-pad)/2, y, w+pad+right, 1.12*h, False


def contrasting_cell(crop):
    """Locate a narrow light cell with dark ink inside an anchored drum window."""
    h, w = crop.shape[:2]
    lab = cv2.cvtColor(crop[h//4:4*h//5], cv2.COLOR_BGR2LAB)
    base = lab[:, w//10:7*w//10]
    mid = np.median(base, axis=(0, 1))
    if np.percentile(base[:,:,0], 90) - mid[0] < 25:
        return False
    for start in range(76, 88, 2):
        cell = lab[:, w*start//100:w*(start+10)//100]
        delta = np.median(cell, axis=(0, 1)) - mid
        ink = np.percentile(cell[:,:,0], 10)
        if (delta[0] > 38 and np.linalg.norm(delta[1:]) >= 3
                and ink < mid[0]+14 and np.mean(cell[:,:,0] >= 247) < .3):
            return True
    return False


def region_trials(trials, oriented, recognize):
    proposals = []
    full = sorted((t for t in trials if t.family == "full"), key=lambda t: (
        t.evidence["dial"], t.strength()), reverse=True)
    for t in full:
        for x, y, w, h, marker in windows(t):
            if not 1.7 < w / max(h, 1) < 10:
                continue
            a = oriented(t.orientation)
            l, u = max(0, round(x-w/2)), max(0, round(y-h/2))
            crop = a[u:round(y+h/2), l:round(x+w/2)]
            if min(crop.shape[:2]) < 8:
                continue
            crop = cv2.resize(crop, (round(64*w/h), 64), interpolation=cv2.INTER_CUBIC)
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            corrected = cv2.createCLAHE(2., (6, 2)).apply(g)
            variants = [crop, cv2.cvtColor(corrected, cv2.COLOR_GRAY2BGR)]
            proposals.append((t, crop, variants, marker))
            if g.std() < 35:
                binary = cv2.threshold(corrected, 0, 255, cv2.THRESH_OTSU)[1]
                variants.append(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))
            if len(proposals) == 3:
                break
        if len(proposals) == 3:
            break
    if not proposals:
        return
    output = recognize([v for _, _, variants, _ in proposals for v in variants])
    results = iter(zip(output.txts, output.scores))
    for t, crop, variants, marker in proposals:
        h, w = crop.shape[:2]
        for variant in variants:
            text, confidence = next(results)
            digits = text.strip()
            if not re.fullmatch(r"\d{4,6}(?:\.\d)?", digits) or confidence < .75:
                continue
            # Never promote unrelated digits produced by enlarging a weak box.
            linked = any(u.pick and (u.pick["raw"] in digits or digits in u.pick["raw"])
                         for u in trials if u.family == "full")
            if not linked and not (t.evidence["dial"] and len(digits) == 6 and confidence >= .90):
                continue
            det = [dict(text=digits, confidence=round(float(confidence), 3),
                        box=[[0,0],[w-1,0],[w-1,h-1],[0,h-1]])]
            evidence = {}
            fields = parse_odometer(det, image=crop, evidence=evidence, drum_window=marker)
            if fields.get("odometer"):
                field = fields["odometer"]
                if (marker and digits.isdigit() and len(digits) == 6 and
                        field.get("decimalStatus") == "ambiguous" and contrasting_cell(crop)):
                    # An off-centre wheel can be trimmed away by equal partitioning.
                    # Keep this secondary placement provisional.
                    field.update(value=int(digits)/10, decimalStatus="decimal",
                                 decimalPlacementConfidence=.84, requiresReview=True,
                                 level="medium", confidence=min(.84, float(confidence)))
                    evidence["pick"].update(analog_tenths=True, decimal_status="decimal",
                                            value=field["value"], decimal_confidence=.84)
                evidence.update(dial=t.evidence["dial"], linked=linked)
                for k in ("trip", "tripA", "tripB", "unit", "temperature"):
                    if t.fields.get(k):
                        fields[k] = t.fields[k]
                trials.append(Trial(t.name+"_region", "region", det, fields, evidence, t.orientation))


def read_dashboard(img, ocr, enhance, lighting, recognize):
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
    if (best.odo.get("level") != "high" or best.strength() < 1.5 or
            len({t.value for t in trials if t.value is not None}) > 1):
        region_trials(trials, oriented, recognize)
        best = choose(trials)
    return best.detections, best.fields, best.name

