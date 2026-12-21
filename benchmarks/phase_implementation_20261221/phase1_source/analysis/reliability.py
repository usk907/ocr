"""Evidence aggregation for legacy dashboard reads. No public response fields."""

from dataclasses import dataclass
import os
import cv2
import re
import numpy as np
from analysis.dashboard import geometry
from analysis.diagnostics import diagnostic_print as print
from analog_deskew import estimate_drum_tilt_angle, rotate_bound, enhance_analog_crop
from parsers.odometer import parse_odometer
from analysis.cropped_odometer import read_cropped_odometer
from analysis.visual_pipeline import run_visual_shadow, run_visual_shadow_candidates
from analysis.odometer_localization import normalize_digit_box


@dataclass
class Trial:
    name: str
    family: str
    detections: list
    fields: dict
    evidence: dict
    orientation: int
    # Metadata only: frames are reconstructed or held by the request pipeline,
    # never retained here. Optional to preserve legacy positional constructors.
    provenance: dict = None
    visual_image: object = None
    visual_window_is_direct: bool = False

    @property
    def odo(self):
        return self.fields.get("odometer") or {}

    @property
    def value(self):
        return self.odo.get("value")

    @property
    def pick(self):
        return self.evidence.get("pick") or {}

    @property
    def support_group(self):
        return "full" if self.family == "adaptive" else self.family


    def strength(self):
        c = self.pick
        if not c:
            return -1
        _, _, w, h = geometry(c)
        label = c["from_odo_box"] or bool(self.evidence["labels"])
        return (
            self.odo["ocrConfidence"]
            + 0.40 * bool(self.evidence.get("km_anchor", False))
            + 0.32 * label
            + 0.18 * c["has_unit"]
            + 0.10 * (self.family == "adaptive" and c.get("analog_tenths", False))
            + 0.15 * (self.family == "region" and c["digits"] == 6)
            + 0.13
            * (
                self.evidence["dial"]
                and c["digits"] == 6
                and not c.get("analog_tenths")
            )
            + 0.24 * (5 <= c["digits"] <= 6)
            + 0.12 * (w > 1.5 * h)
            + 0.32 * bool(c.get("analog_tenths"))
            - 0.32 * c["suspected_noisy"]
            - 0.45 * c["suspected_clipped"]
            - 0.13 * (c["decimal_status"] == "ambiguous")
        )



def _trial_provenance(frame_id, parent_frame_id, image, orientation,
                      preprocessing, coordinate_space="frame",
                      transformations=None, crop_bounds=None):
    """Build JSON-safe provenance without retaining image data."""
    if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
        dimensions = None
        available = False
    else:
        dimensions = {"height": int(image.shape[0]), "width": int(image.shape[1])}
        available = True
    return {
        "frame_id": frame_id,
        "parent_frame_id": parent_frame_id,
        "image_dimensions": dimensions,
        "orientation": int(orientation) if orientation is not None else None,
        "preprocessing": preprocessing,
        "coordinate_space": coordinate_space,
        "transformations": transformations,
        "crop_bounds": crop_bounds,
        "available": available,
    }


def resolve_full_trial_frame(source_image, trial):
    """Recreate a full-family OCR frame and validate it against provenance."""
    if trial.family != "full":
        return None, "unsupported_trial_family"
    if trial.orientation not in (0, 1, 2, 3):
        return None, "unsupported_orientation"
    if not trial.provenance or not trial.provenance.get("available"):
        return None, "provenance_unavailable"
    rotation_codes = (None, cv2.ROTATE_90_CLOCKWISE,
                      cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180)
    frame = source_image if trial.orientation == 0 else cv2.rotate(
        source_image, rotation_codes[trial.orientation]
    )
    expected = trial.provenance.get("image_dimensions")
    if not expected or expected != {"height": int(frame.shape[0]), "width": int(frame.shape[1])}:
        return None, "frame_dimension_mismatch"
    return frame, None


def choose(trials):
    def score(t):
        if t.value is None:
            return (-1, len(t.fields.get("trip") or {}), len(t.detections))
        matches = [u for u in trials if u.value == t.value]
        independent = len({u.support_group for u in matches}) > 1
        repeated = len({u.orientation for u in matches}) > 1
        prefix_matches = [
            u
            for u in matches
            if u.evidence.get("recovered_prefix")
            and u.odo.get("ocrConfidence", 0) >= 0.90
        ]

        prefix_bonus = (
            0.20
            if t.evidence.get("recovered_prefix") and len(prefix_matches) >= 2
            else 0.0
        )

        return (
            t.strength() + 0.23 * independent + 0.11 * repeated + prefix_bonus,
            t.odo["confidence"],
            len(t.detections),
        )

    winner = max(trials, key=score)

    for t in trials:
        if t.value is not None:
            print(
                f"[OCR-RANK] "
                f"pass={t.name} "
                f"value={t.value} "
                f"family={t.family} "
                f"strength={t.strength():.3f} "
                f"rank={score(t)[0]:.3f} "
                f"recovered_prefix="
                f"{t.evidence.get('recovered_prefix', False)}",
                flush=True,
            )

    print(f"[OCR-WINNER] " f"value={winner.value} " f"pass={winner.name}", flush=True)
    if winner.pick.get("analog_tenths"):
        # A padded crop may reproduce the digits but dilute the polarity signal.
        matching = [
            u for u in trials if u.value == winner.value and u.pick.get("analog_tenths")
        ]
        return max(matching, key=lambda u: (u.odo["confidence"], u.family == "full"))
    return winner


def windows(trial):
    """Generate bounded recovery windows around distance readings."""

    if trial.evidence["dial"]:
        for d in trial.detections:
            if d["text"].lower().strip() == "km":
                x, y, w, h = geometry(d)
                yield x - 2.1 * w, y - 1.7 * h, 5.35 * w, 2 * h, True

    c = trial.pick

    if not c:
        return

    x, y, w, h = geometry(c)

    print(
        f"[OCR-WINDOW] "
        f"pass={trial.name} "
        f"raw={c.get('raw')} "
        f"width={w:.2f} "
        f"height={h:.2f} "
        f"ratio={w / max(h, 1):.3f} "
        f"dial={trial.evidence.get('dial')} "
        f"box={c.get('box')}",
        flush=True,
    )

    if w <= 1.5 * h:
        print("[OCR-WINDOW] Rejected by aspect ratio", flush=True)
        return

    # Preserve the existing padded candidate window.
    pad = w * 0.12

    right = w * 0.44 if trial.evidence["dial"] and c["digits"] < 6 else pad

    yield (x + (right - pad) / 2, y, w + pad + right, 1.12 * h, False)

    # Retry with additional space on both sides to recover
    # potentially clipped leading or trailing digits.
    if c["digits"] < 6 or c.get("suspected_clipped"):
        digit_pitch = w / max(c["digits"], 1)

        # Recover missing leading digits without
        # including nearby labels on the right.
        left_pad = max(pad, digit_pitch * 1.5)
        right_pad = digit_pitch * 0.05

        yield (
            x + (right_pad - left_pad) / 2,
            y,
            w + left_pad + right_pad,
            1.30 * h,
            False,
        )

        # Preserve bilateral recovery for other displays.
        left_pad = max(pad, digit_pitch * 1.25)
        right_pad = max(right, digit_pitch * 1.25)

        yield (
            x + (right_pad - left_pad) / 2,
            y,
            w + left_pad + right_pad,
            1.30 * h,
            False,
        )


def contrasting_cell(crop):
    """Locate a narrow light cell with dark ink inside an anchored drum window."""
    h, w = crop.shape[:2]
    lab = cv2.cvtColor(crop[h // 4 : 4 * h // 5], cv2.COLOR_BGR2LAB)
    base = lab[:, w // 10 : 7 * w // 10]
    mid = np.median(base, axis=(0, 1))
    if np.percentile(base[:, :, 0], 90) - mid[0] < 25:
        return False
    for start in range(76, 88, 2):
        cell = lab[:, w * start // 100 : w * (start + 10) // 100]
        delta = np.median(cell, axis=(0, 1)) - mid
        ink = np.percentile(cell[:, :, 0], 10)
        if (
            delta[0] > 38
            and np.linalg.norm(delta[1:]) >= 3
            and ink < mid[0] + 14
            and np.mean(cell[:, :, 0] >= 247) < 0.3
        ):
            return True
    return False


def rectify_candidate(frame, candidate, left_pad=0.0, right_pad=0.0, vertical_pad=0.08, return_transform=False):
    # OCR boxes may describe a complete digit row whose long axis is vertical
    # in the current rotated frame. Normalize the corner order before applying
    # the aspect-ratio gate and homography; do not reject it as a narrow box.
    raw_points = np.asarray(candidate.get("box", []), dtype=np.float32)
    if raw_points.shape != (4, 2):
        return None
    raw_width = (np.linalg.norm(raw_points[1] - raw_points[0]) + np.linalg.norm(raw_points[2] - raw_points[3])) / 2
    raw_height = (np.linalg.norm(raw_points[3] - raw_points[0]) + np.linalg.norm(raw_points[2] - raw_points[1])) / 2
    if raw_height > raw_width and int(candidate.get("digits", 0) or 0) < 5:
        return None

    points = normalize_digit_box(raw_points)
    if points is None:
        return None

    tl, tr, br, bl = points

    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2

    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2

    if width < 8 or height < 8:
        return None

    ratio = width / height

    if not 1.7 < ratio < 10:
        return None

    horizontal_top = tr - tl
    horizontal_bottom = br - bl

    tl = tl - horizontal_top * left_pad
    bl = bl - horizontal_bottom * left_pad

    tr = tr + horizontal_top * right_pad
    br = br + horizontal_bottom * right_pad

    vertical_left = bl - tl
    vertical_right = br - tr

    tl = tl - vertical_left * vertical_pad
    tr = tr - vertical_right * vertical_pad

    bl = bl + vertical_left * vertical_pad
    br = br + vertical_right * vertical_pad

    src = np.array([tl, tr, br, bl], dtype=np.float32)

    out_h = 96
    out_w = round(out_h * ratio * (1 + left_pad + right_pad) / (1 + 2 * vertical_pad))

    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(src, dst)

    warped = cv2.warpPerspective(
        frame,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return (warped, matrix, src, dst) if return_transform else warped


def region_trials(trials, oriented, recognize, source=None):
    proposals = []
    best_trial = choose(trials)
    full = sorted(
        (t for t in trials if t.family == "full"),
        key=lambda t: (
            t.value is not None,
            t.value is not None and t.value == best_trial.value,
            t.orientation == best_trial.orientation,
            t.evidence["dial"],
            t.strength(),
        ),
        reverse=True,
    )

    for t in full:
        print(
            f"[OCR-CROP-PRIORITY] "
            f"pass={t.name} "
            f"value={t.value} "
            f"strength={t.strength():.3f}",
            flush=True,
        )
    for t in full:
        c = t.pick

        # Recover tilted digital odometer displays.
        if c and not t.evidence.get("dial"):
            points = np.asarray(c.get("box", []), dtype=np.float32)

            if points.shape == (4, 2):
                tl, tr, br, bl = points

                dx = float(tr[0] - tl[0])
                dy = float(tr[1] - tl[1])

                angle = abs(np.degrees(np.arctan2(dy, dx)))

                if 12 <= angle <= 45 and 4 <= c.get("digits", 0) <= 6:
                    frame = oriented(t.orientation)

                    padding_options = (
                        (0.0, 0.0),
                        (0.25, 0.05),
                        (0.40, 0.05),
                    )

                    for left_pad, right_pad in padding_options:
                        crop = rectify_candidate(
                            frame,
                            c,
                            left_pad=left_pad,
                            right_pad=right_pad,
                        )

                        if crop is None:
                            continue

                        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

                        corrected = cv2.createCLAHE(2.0, (6, 2)).apply(gray)

                        variants = [
                            crop,
                            cv2.cvtColor(corrected, cv2.COLOR_GRAY2BGR),
                        ]

                        proposals.append((t, crop, variants, False))

                        print(
                            f"[OCR-DIGITAL-RECTIFY] "
                            f"pass={t.name} "
                            f"angle={angle:.2f} "
                            f"shape={crop.shape} "
                            f"left={left_pad} "
                            f"right={right_pad}",
                            flush=True,
                        )

                        if len(proposals) >= 3:
                            break

                    if len(proposals) >= 3:
                        break

        # Preserve existing analog recovery.
        if c and t.evidence.get("dial"):
            _, _, bw, bh = geometry(c)

            needs_boundary_recovery = (
                c.get("digits", 0) == 6
                and not c.get("analog_tenths", False)
                and c.get("decimal_status") in ("whole", "ambiguous")
            )
            if (
                bw / max(bh, 1) <= 1.5
                or c.get("digits", 0) < 5
                or needs_boundary_recovery
            ):
                frame = oriented(t.orientation)

                if needs_boundary_recovery:
                    padding_options = ((0.0, 0.20), (-0.12, 0.20), (-0.17, 0.25))
                elif bw / max(bh, 1) <= 1.5:
                    padding_options = (
                        (0.0, 0.0),
                        (0.30, 0.05),
                        (0.30, 0.25),
                    )
                else:
                    padding_options = (
                        (0.0, 0.25),
                        (0.0, 0.50),
                        (0.15, 0.50),
                    )

                for left_pad, right_pad in padding_options:
                    crop = rectify_candidate(
                        frame, c, left_pad=left_pad, right_pad=right_pad
                    )

                    if crop is None:
                        continue

                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

                    corrected = cv2.createCLAHE(2.0, (6, 2)).apply(gray)

                    variants = [crop, cv2.cvtColor(corrected, cv2.COLOR_GRAY2BGR)]

                    proposals.append((t, crop, variants, False))

                    print(
                        f"[OCR-RECTIFY] "
                        f"pass={t.name} "
                        f"shape={crop.shape} "
                        f"left={left_pad} "
                        f"right={right_pad}",
                        flush=True,
                    )

                    if len(proposals) >= 3:
                        break

                if len(proposals) >= 3:
                    break

        for x, y, w, h, marker in windows(t):
            ratio = w / max(h, 1)
            if not 1.7 < ratio < 10:
                print(
                    f"[OCR-CROP] Rejected " f"pass={t.name} " f"ratio={ratio:.3f}",
                    flush=True,
                )
                continue
            a = oriented(t.orientation)
            l, u = max(0, round(x - w / 2)), max(0, round(y - h / 2))
            r, b = round(x + w / 2), round(y + h / 2)
            if source is not None:
                native = source(t.orientation)
                sx, sy = native.shape[1] / a.shape[1], native.shape[0] / a.shape[0]
                crop = native[
                    round(u * sy) : round(b * sy), round(l * sx) : round(r * sx)
                ]
            else:
                crop = a[u:b, l:r]
            if min(crop.shape[:2]) < 8:
                continue
            crop = cv2.resize(
                crop, (round(64 * w / h), 64), interpolation=cv2.INTER_CUBIC
            )
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

            corrected = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 2)).apply(g)

            variants = [crop, cv2.cvtColor(corrected, cv2.COLOR_GRAY2BGR)]

            if g.std() < 35:
                binary = cv2.threshold(
                    corrected, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )[1]

                variants.append(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))

            # Additional recovery for weak or incomplete readings.
            if t.pick and (
                t.pick["digits"] < 5
                or t.pick.get("suspected_clipped")
                or t.odo.get("requiresReview")
            ):
                adaptive = cv2.adaptiveThreshold(
                    corrected,
                    255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY,
                    21,
                    5,
                )

                variants.append(cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR))

            proposals.append((t, crop, variants, marker))
            if len(proposals) == 3:
                break
        if len(proposals) == 3:
            break
    print(f"[OCR-PROPOSALS] count={len(proposals)}", flush=True)

    if not proposals:
        return
    output = recognize([v for _, _, variants, _ in proposals for v in variants])
    results = iter(zip(output.txts, output.scores))
    for t, crop, variants, marker in proposals:
        h, w = crop.shape[:2]
        for variant in variants:
            text, confidence = next(results, ("", 0))
            digits = text.strip()
            if re.fullmatch(r"\d{1,3}\s+\d{3}", digits):
                digits = re.sub(r"\s+", "", digits)
            print(
                f"[OCR-REGION] "
                f"pass={t.name} "
                f"original={t.pick.get('raw')} "
                f"recognized={digits} "
                f"confidence={confidence:.3f}",
                flush=True,
            )
            if not re.fullmatch(r"\d{4,6}(?:\.\d)?", digits) or confidence < 0.75:
                continue
            # Never promote unrelated digits produced by enlarging a weak box.
            linked = any(
                u.pick and (u.pick["raw"] in digits or digits in u.pick["raw"])
                for u in trials
                if u.family == "full"
            )
            if not linked and not (
                t.evidence["dial"] and len(digits) == 6 and confidence >= 0.90
            ):
                continue
            det = [
                dict(
                    text=digits,
                    confidence=round(float(confidence), 3),
                    box=[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
                )
            ]
            evidence = {}
            fields = parse_odometer(
                det, image=crop, evidence=evidence, drum_window=marker
            )
            if fields.get("odometer"):
                field = fields["odometer"]
                if (
                    marker
                    and digits.isdigit()
                    and len(digits) == 6
                    and field.get("decimalStatus") == "ambiguous"
                    and contrasting_cell(crop)
                ):
                    # An off-centre wheel can be trimmed away by equal partitioning.
                    # Keep this secondary placement provisional.
                    field.update(
                        value=int(digits) / 10,
                        decimalStatus="decimal",
                        decimalPlacementConfidence=0.84,
                        requiresReview=True,
                        level="medium",
                        confidence=min(0.84, float(confidence)),
                    )
                    evidence["pick"].update(
                        analog_tenths=True,
                        decimal_status="decimal",
                        value=field["value"],
                        decimal_confidence=0.84,
                    )
                evidence.update(dial=t.evidence["dial"], linked=linked)

                # Preserve the original odometer label association
                # when a crop recovers additional leading digits.
                original_raw = t.pick.get("raw", "")

                recovered_prefix = (
                    linked
                    and original_raw.isdigit()
                    and digits.isdigit()
                    and len(digits) == len(original_raw) + 1
                    and digits.endswith(original_raw)
                    and not t.evidence["dial"]
                    and (
                        bool(t.pick.get("from_odo_box") or t.evidence.get("labels"))
                        or float(confidence) >= 0.90
                    )
                )

                if recovered_prefix:
                    evidence["recovered_prefix"] = True
                    evidence["labels"] = t.evidence.get("labels", [])

                    # Keep recovered readings provisional.
                    field["requiresReview"] = True
                    field["level"] = "medium"
                    field["confidence"] = min(field["confidence"], 0.89)
                for k in ("trip", "tripA", "tripB", "unit", "temperature"):
                    if t.fields.get(k):
                        fields[k] = t.fields[k]
                trials.append(
                    Trial(
                        t.name + "_region",
                        "region",
                        det,
                        fields,
                        evidence,
                        t.orientation,
                        _trial_provenance(
                            f"{t.name}_region_{len(trials)}", t.name, crop,
                            t.orientation, "region_recovery",
                            coordinate_space="crop_local",
                            transformations={"type": "perspective_warp", "matrix": None,
                                             "matrix_status": "not_retained"},
                        ),
                        crop if os.getenv("OCR_VISUAL_SHADOW", "0") == "1" else None,
                        True,
                    )
                )


def recover_unselected_km_window(trials, oriented, recognize):
    """Bounded fallback for a readable dial with no selected distance candidate.

    Require repeated numeric recognition and visual wheel evidence. A crop is
    not independent confirmation of a full-frame read. Always require review.
    """
    options = []
    for t in trials:
        if t.family != "full" or t.value is not None or not t.evidence.get("dial"):
            continue
        ticks = {
            d["text"].strip()
            for d in t.detections
            if re.fullmatch(r"(?:[1-9]0|1[0-9]0|200)", d["text"].strip())
            and d["confidence"] >= 0.90
            and geometry(d)[2] > geometry(d)[3]
        }
        if len(ticks) < 5:
            continue
        for d in t.detections:
            if d["text"].strip().lower() != "km" or d["confidence"] < 0.90:
                continue
            x, y, w, h = geometry(d)
            if not 1.15 < w / max(h, 1) < 4:
                continue
            options.append((len(ticks), d["confidence"], t, x, y, w, h))
    if not options:
        return
    _, _, t, x, y, w, h = max(options, key=lambda v: v[:2])
    frame = oriented(t.orientation)
    accepted = []
    for left, top, right, bottom in ((4.5, 2.8, 0.35, 0.45), (4.8, 3.0, 0.45, 0.35)):
        l, u = max(0, round(x - left * w)), max(0, round(y - top * h))
        r, b = min(frame.shape[1], round(x + right * w)), min(
            frame.shape[0], round(y - bottom * h)
        )
        if r - l < 30 or b - u < 12 or not 2 < (r - l) / (b - u) < 10:
            continue
        crop = cv2.resize(
            frame[u:b, l:r],
            (round(96 * (r - l) / (b - u)), 96),
            interpolation=cv2.INTER_CUBIC,
        )
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.createCLAHE(2.0, (6, 2)).apply(gray)
        output = recognize([crop, cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)])
        readings = (
            list(zip(output.txts, output.scores))
            if output.txts is not None and output.scores is not None
            else []
        )
        print(
            f"[OCR-KM-ANCHOR] pass={t.name} bounds={(l,u,r,b)} readings={readings}",
            flush=True,
        )
        if len(readings) != 2:
            continue
        raw = str(readings[0][0]).strip()
        if (
            not re.fullmatch(r"[0-9]{5,6}", raw)
            or raw != str(readings[1][0]).strip()
            or min(float(v[1]) for v in readings) < 0.85
        ):
            continue
        confidence = min(float(v[1]) for v in readings)
        ch, cw = crop.shape[:2]
        det = [
            dict(
                text=raw,
                confidence=confidence,
                box=[[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]],
            )
        ]
        evidence = {}
        fields = parse_odometer(det, image=crop, evidence=evidence, drum_window=True)
        field = fields.get("odometer") or {}

        if not field or not evidence.get("pick"):
            continue

        if len(raw) == 6:
            if field.get("decimalStatus") != "decimal" or not evidence.get(
                "pick", {}
            ).get("analog_tenths"):
                continue

            if field.get("decimalPlacementConfidence", 0) < 0.85:
                continue

        elif len(raw) == 5:
            if field.get("value") != int(raw):
                continue

            field.update(
                requiresReview=True,
                level="medium",
                confidence=min(0.84, field["confidence"]),
            )

        accepted.append((raw, det, fields, evidence))
    if len(accepted) != 2 or accepted[0][0] != accepted[1][0]:
        return
    _, det, fields, evidence = accepted[0]
    fields["odometer"].update(
        requiresReview=True,
        level="medium",
        confidence=min(0.84, fields["odometer"]["confidence"]),
    )
    evidence.update(dial=True, linked=False, km_anchor=True)
    if t.fields.get("unit"):
        fields["unit"] = t.fields["unit"]
    trials.append(
        Trial(
            t.name + "_km_anchor", "region", det, fields, evidence, t.orientation,
            _trial_provenance(
                f"{t.name}_km_anchor_{len(trials)}", t.name, crop,
                t.orientation, "km_anchor_crop", coordinate_space="crop_local",
                transformations={"type": "crop_resize", "bounds": (l, u, r, b)},
                crop_bounds=(l, u, r, b),
            ),
            crop if os.getenv("OCR_VISUAL_SHADOW", "0") == "1" else None,
            True,
        )
    )


def retry_short_drum(best, trials, oriented, recognize):
    """Recover a clipped contrasting end cell without synthesizing digits."""
    prefix = best.pick.get("raw", "")
    if len(prefix) != 5 or not prefix.isdigit() or not best.evidence["dial"]:
        return
    for t in trials:
        if t.family != "full" or not t.evidence["dial"] or not t.pick:
            continue
        count = t.pick["digits"]
        x, y, w, h = geometry(t.pick)
        if count not in (4, 5) or not prefix.startswith(t.pick["raw"]) or w < 2 * h:
            continue
        tl, tr = t.pick["box"][:2]
        pitch = (tr[0] - tl[0]) / count
        if pitch < 4:
            continue
        left = round(tl[0])
        top = round(y - 0.35 * h)
        right = round(left + 6.1 * pitch)
        bottom = top + round(1.2 * h)

        frame = oriented(t.orientation)
        frame_h, frame_w = frame.shape[:2]

        if left < 0 or top < 0 or right > frame_w or bottom > frame_h:
            continue

        raw = frame[top:bottom, left:right]
        if raw.shape[1] != right - left or min(raw.shape[:2]) < 12:
            continue
        split = round(5 * pitch)
        g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        band = g[len(g) // 4 : 3 * len(g) // 4]
        if np.median(band[:, split:]) - np.median(band[:, :split]) < 25:
            continue
        g[:, split:] = 255 - g[:, split:]
        g = cv2.resize(g, (240, 72), interpolation=cv2.INTER_CUBIC)
        output = recognize(
            [cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) for v in (g, cv2.equalizeHist(g))]
        )
        if (
            not output.txts
            or len(output.txts) != 2
            or output.txts[0] != output.txts[1]
            or not re.fullmatch(r"\d{6}", output.txts[0])
            or not output.txts[0].startswith(prefix)
            or min(output.scores) < 0.85
        ):
            continue
        h, w = raw.shape[:2]
        det = [
            dict(
                text=output.txts[0],
                confidence=round(float(min(output.scores)), 3),
                box=[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
            )
        ]
        evidence = {}
        fields = parse_odometer(det, image=raw, evidence=evidence, drum_window=True)
        if (fields.get("odometer") or {}).get("decimalStatus") == "decimal":
            evidence.update(dial=True, linked=True)
            trials.append(
                Trial(
                    t.name + "_polarity", "region", det, fields, evidence, t.orientation,
                    _trial_provenance(
                        f"{t.name}_polarity_{len(trials)}", t.name, raw,
                        t.orientation, "polarity_recovery", "crop_local",
                        transformations={"type": "crop_invert_resize", "bounds": (left, top, right, bottom)},
                        crop_bounds=(left, top, right, bottom),
                    ),
                    raw if os.getenv("OCR_VISUAL_SHADOW", "0") == "1" else None,
                    True,
                )
            )
            return


def validate(best, trials):
    """Evidence ceilings. Repeated angles and versions of a crop count once."""
    c, field = best.pick, best.odo
    if not c:
        return
    support = {t.support_group for t in trials if t.value == best.value}
    confirmed_wheel = c.get("analog_tenths") and len(support) >= 2
    rival = any(
        t.value is not None
        and t.value != best.value
        and not (confirmed_wheel and t.family == "region" and t.pick["raw"] == c["raw"])
        and t.strength() >= best.strength() - 0.28
        for t in trials
    )
    labeled = c["from_odo_box"] or bool(best.evidence["labels"])
    drum = c.get("analog_tenths", False)
    dial = best.evidence["dial"]
    _, _, w, h = geometry(c)
    pitch = max(w, h) / max(c["digits"] * min(w, h), 1)
    credible = 0.28 <= pitch <= 1.5
    short = c["digits"] < 5 and not labeled and not c["has_unit"]
    uncertain_end = dial and c["digits"] == 5 and not labeled and not c["has_unit"]
    dimensions = {
        "recognition": field["ocrConfidence"],
        "display": 0.98 if labeled or drum else 0.94 if c["has_unit"] or dial else 0.86,
        "selection": 0.83 if rival or len(best.evidence["eligible"]) > 1 else 0.99,
        "completeness": 0.79 if short or uncertain_end or not credible else 0.98,
        "placement": field.get("decimalPlacementConfidence", 1.0),
        "consistency": (
            0.97 if len(support) >= 2 else 0.91 if labeled and c["has_unit"] else 0.87
        ),
    }
    best.evidence["dimensions"] = dimensions
    score = min(field["confidence"], *dimensions.values())
    if short and not labeled:
        clocks = {
            m[1] + m[2]
            for t in trials
            for d in t.detections
            if (m := re.search(r"\b(\d{1,2}):(\d{2})\b", d["text"]))
        }
        if c["raw"] in clocks:
            score = min(score, 0.65)
    if best.family == "region" and not best.evidence.get("linked") and not drum:
        if best.evidence.get("km_anchor", False):
            score = min(score, 0.79)
        else:
            score = min(score, 0.65)
    if score < 0.90:
        field.update(requiresReview=True, level="medium" if score >= 0.70 else "low")
    field["confidence"] = round(score, 3)

    # A clean crop cannot erase contradictory evidence from its parent frame.
    same_raw = [t for t in trials if t.value is not None and t.pick.get("raw") == c.get("raw")]
    ambiguous_parent = any(
        t.family == "full" and t.pick.get("suspected_noisy")
        and t.pick.get("decimal_status") == "ambiguous" for t in same_raw
    )
    conflicting_scale = any(
        t.value != best.value and t.pick.get("analog_tenths") != c.get("analog_tenths")
        and t.odo.get("ocrConfidence", 0) >= .90 for t in same_raw
    )
    missing_wheel = any(
        t.pick.get("analog_tenths") and t.pick.get("raw", "").startswith(c.get("raw", ""))
        and t.pick.get("digits") == c.get("digits", 0) + 1
        and t.odo.get("ocrConfidence", 0) >= .90 for t in trials
    )
    zero_wheel_conflict = bool(c.get("analog_tenths") and c.get("raw", "").endswith("0")) and any(
        t.value == best.value and t.pick.get("digits") == c.get("digits", 0) - 1
        and not t.pick.get("is_decimal") and t.odo.get("ocrConfidence", 0) >= .90
        for t in trials
    )
    if ambiguous_parent or conflicting_scale or missing_wheel or zero_wheel_conflict:
        field["requiresReview"] = True
        best.evidence["acceptance_blockers"] = {
            "ambiguous_parent": ambiguous_parent, "conflicting_scale": conflicting_scale,
            "missing_wheel": missing_wheel,
            "zero_wheel_conflict": zero_wheel_conflict,
        }


def experimental_selection(best, trials, oriented, enhance, lighting, recognize):
    """Bounded support for existing candidates; guarded until regression validation."""
    if os.getenv("OCR_EXPERIMENTAL_RANKING", "0") != "1":
        return best
    candidates = [t for t in trials if t.value is not None]
    cache = {}
    # A longer raw OCR string can recover a leading wheel dropped by preprocessing.
    for candidate in sorted(candidates, key=lambda t: t.strength(), reverse=True):
        raw, short = candidate.pick.get("raw", ""), best.pick.get("raw", "")
        if (candidate.family == "full" and not candidate.evidence.get("dial")
                and len(raw) == len(short) + 1 and len(raw) >= 5 and raw.endswith(short)
                and candidate.orientation == best.orientation
                and candidate.odo.get("ocrConfidence", 0) >= .90
                and not candidate.pick.get("suspected_clipped")):
            crop = rectify_candidate(oriented(candidate.orientation), candidate.pick)
            if crop is not None:
                result = recognize([crop])
                text, confidence = next(iter(zip(result.txts, result.scores)), ("", 0))
                print(f"[OCR-PREFIX-VERIFY] text={text} confidence={confidence}", flush=True)
                observed = re.fullmatch(r"(\d{5,7})\s*(?:km|m)?", text.strip(), re.IGNORECASE)
                if observed and observed.group(1) == raw and confidence >= .90:
                    recovered = recovered_trial(candidate, crop, raw, float(confidence), trials)
                    if recovered.value is not None:
                        best = recovered
                        print(f"[OCR-EXPERIMENTAL] selected_complete_prefix={candidate.name}", flush=True)
            break
    if not any(t.value != best.value for t in candidates) and not best.pick.get("suspected_noisy"):
        return best
    from analysis.supporting_wheels import supporting_wheels
    supported = []
    mechanical = [t for t in candidates if t.family in ("full", "adaptive")
                  and t.evidence.get("dial") and t.pick.get("digits") == 6
                  and t.pick.get("decimal_status") in ("decimal", "whole", "ambiguous")
                  and not t.pick.get("suspected_noisy")
                  and t.odo.get("ocrConfidence", 0) >= .80]
    for t in sorted(mechanical, key=lambda t: (t.pick.get("digits") == 6, t.strength()), reverse=True)[:3]:
        frame = oriented(t.orientation)
        if t.family == "adaptive":
            frame = enhance(frame, lighting)
        crop = rectify_candidate(frame, t.pick)
        result = supporting_wheels(crop, 6, mechanical=True, cache=cache)
        print(f"[OCR-WHEEL-SUPPORT] trial={t.name} result={result}", flush=True)
        t.evidence["wheel_support"] = result
        if (result.get("digits") == t.pick.get("raw")
                and min(result.get("digitSupport", [0])) >= .80
                and min(result.get("digitMargins", [0])) >= .50):
            supported.append(t)
        strong_identity = (result.get("status") == "ok"
                           and min(result.get("digitSupport", [0])) >= .80
                           and min(result.get("digitMargins", [0])) >= .50)
        # Placement-only recovery keeps the existing digit string, which must
        # already have been observed in more than one orientation.
        scale_only = (result.get("digits") == t.pick.get("raw") == best.pick.get("raw")
                      and not best.pick.get("analog_tenths")
                      and len({u.orientation for u in candidates
                               if u.pick.get("raw") == t.pick.get("raw")}) >= 2)
        if strong_identity or scale_only:
            recognized = recognize([crop])
            text, confidence = next(iter(zip(recognized.txts, recognized.scores)), ("", 0))
            digits = text.strip().replace(" ", "")
            print(f"[OCR-WHEEL-CONFIRM] text={text} score={confidence}", flush=True)
            if digits == result["digits"] and confidence >= .90:
                recovered = recovered_trial(t, crop, digits, float(confidence), trials)
                if recovered.value is not None:
                    supported.append(recovered)
    if supported:
        candidate = max(supported, key=lambda t: (t.family == "verified_region", t.strength()))
        # Supporting agreement may recover a complete prefix/suffix but must not
        # replace a separately verified tenths reading of the same physical row.
        same_digits = candidate.pick.get("raw") == best.pick.get("raw")
        incomplete = best.pick.get("digits", 0) < 5 or (
            candidate.pick.get("digits", 0) == best.pick.get("digits", 0) + 1
            and best.pick.get("raw", "") in candidate.pick.get("raw", ""))
        better_placement = same_digits and candidate.pick.get("analog_tenths") and not best.pick.get("analog_tenths")
        if ((not same_digits or better_placement) and candidate.strength() >= best.strength() - .55
                and (incomplete or better_placement
                     or best.odo.get("requiresReview", best.odo.get("level") != "high"))):
            best = candidate
            best.odo["requiresReview"] = True
    return best


def recovered_trial(parent, crop, digits, confidence, trials):
    """Parse an observed, independently re-read crop with existing decimal logic."""
    h, w = crop.shape[:2]
    detections = [dict(text=digits, confidence=confidence,
                      box=[[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])]
    evidence = {}
    fields = parse_odometer(detections, image=crop, evidence=evidence,
                            drum_window=bool(parent.evidence.get("dial")))
    if fields.get("odometer"):
        fields["odometer"].update(requiresReview=True, level="medium",
                                  confidence=min(.83, fields["odometer"]["confidence"]))
    evidence.update(dial=parent.evidence.get("dial", False), linked=True)
    provenance = _trial_provenance(
        parent.name + ":verified_crop", (parent.provenance or {}).get("frame_id"),
        crop, parent.orientation, "bounded_rectification", "crop_local",
        transformations={"matrix_status": "not_retained"})
    trial = Trial(parent.name + "_verified_crop", "verified_region", detections, fields,
                  evidence, parent.orientation, provenance)
    trials.append(trial)
    return trial


def read_dashboard(img, ocr, enhance, lighting, recognize, source=None):
    trials = []
    rotations = [
        None,
        cv2.ROTATE_90_CLOCKWISE,
        cv2.ROTATE_90_COUNTERCLOCKWISE,
        cv2.ROTATE_180,
    ]

    def oriented(index):
        return cv2.rotate(img, rotations[index]) if index else img

    def native(index):
        return cv2.rotate(source, rotations[index]) if index else source

    def add(name, family, index, raw, processed=None, provenance_transform=None):
        evidence = {}
        det = ocr(raw if processed is None else processed)

        print(
            f"\n[OCR-PASS] name={name} "
            f"orientation={index} "
            f"shape={raw.shape} "
            f"detections={len(det)}",
            flush=True,
        )

        for d in det:
            print(
                f"[OCR-DETECTION] "
                f"pass={name} "
                f"text={d.get('text')} "
                f"confidence={d.get('confidence')} "
                f"box={d.get('box')}",
                flush=True,
            )

        fields = parse_odometer(det, image=raw, evidence=evidence)

        print(
            f"[OCR-PARSED] "
            f"pass={name} "
            f"odometer={fields.get('odometer')} "
            f"dial={evidence.get('dial')} "
            f"labels={evidence.get('labels')}",
            flush=True,
        )

        print(
            f"[OCR-ELIGIBLE] " f"pass={name} " f"candidates={evidence.get('eligible')}",
            flush=True,
        )

        print(
            f"[OCR-PICK] " f"pass={name} " f"candidate={evidence.get('pick')}",
            flush=True,
        )

        parent = "source:decoded_image"
        if family == "full":
            transform = {"type": "rotation", "code": index if index else None,
                         "exact_matrix": None, "matrix_status": "not_retained"}
            space = "oriented_frame"
        elif family == "adaptive":
            transform = {"type": "adaptive_enhancement", "rotation": index,
                         "exact_matrix": None, "matrix_status": "not_applicable"}
            space = "oriented_frame"
            parent = f"orientation:{index}"
        elif family == "deskew":
            transform = {"type": "center_crop_rotate_resize", "rotation": index,
                         "angle": name.rsplit("_", 1)[-1], "exact_matrix": None,
                         "matrix_status": "not_retained"}
            space = "deskew_crop_local"
            parent = f"orientation:{index}"
        else:
            transform, space = None, "unknown"
        trials.append(Trial(
            name, family, det, fields, evidence, index,
            _trial_provenance(f"{family}:{name}", parent, processed if processed is not None else raw, index,
                              "original" if family == "full" else family,
                              space, provenance_transform or transform),
            processed if family == "deskew" else None,
            False,
        ))

    for i, name in enumerate(
        ("original", "rotated_90_cw", "rotated_90_ccw", "rotated_180")
    ):
        add(name, "full", i, oriented(i))
        t = trials[-1]
        if t.odo.get("level") == "high" and (
            t.pick.get("from_odo_box") or t.pick.get("analog_tenths")
        ):
            break
        if (
            i >= 1
            and t.value is not None
            and t.pick["digits"] >= 5
            and any(u.value == t.value for u in trials[:-1])
            and not t.pick["requires_review"]
        ):
            break

    best = choose(trials)
    i = best.orientation
    raw = oriented(i)
    if best.odo.get("level") != "high" or best.strength() < 1.4:
        add(
            best.name + ("_night_lift" if lighting == "night" else "_day_glare"),
            "adaptive",
            i,
            raw,
            enhance(raw, lighting),
        )
        best = choose(trials)
        if best.odo.get("level") != "high" or best.strength() < 1.3:
            h, w = raw.shape[:2]
            x0, y0 = int(0.15 * w), int(0.15 * h)
            crop = raw[y0 : int(0.85 * h), x0 : int(0.85 * w)]
            if min(crop.shape[:2]) >= 24:
                angle = estimate_drum_tilt_angle(crop) or 0.0
                source_crop_dims = (int(crop.shape[1]), int(crop.shape[0]))
                crop, affine = rotate_bound(crop, angle, return_transform=True)
                rotated_dims = (int(crop.shape[1]), int(crop.shape[0]))
                processed = enhance_analog_crop(crop)
                scale = 1.75
                resized = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                # Existing OCR still receives `processed`; resized is not used for recognition.
                add(
                    f"{best.name}_analog_deskew_{angle:g}deg", "deskew", i, resized, processed,
                    {"type": "center_crop_rotate_bound", "crop_bounds": (x0, y0, int(0.85*w), int(0.85*h)),
                     "source_dimensions": {"height": int(h), "width": int(w)},
                     "crop_dimensions": {"height": source_crop_dims[1], "width": source_crop_dims[0]},
                     "rotation_degrees": float(angle), "affine": affine.tolist(),
                     "inverse_affine": cv2.invertAffineTransform(affine).tolist(),
                     "rotated_dimensions": {"height": rotated_dims[1], "width": rotated_dims[0]},
                     "resize_scale": scale, "resize_applied_to_detection_frame": False,
                     "postprocessing": "enhance_analog_crop; no geometry change"},
                )
    best = choose(trials)

    short_reading = best.value is not None and best.pick.get("digits", 0) < 5

    conflicting_readings = len({t.value for t in trials if t.value is not None}) > 1

    needs_recovery = (
        best.odo.get("level") != "high"
        or best.strength() < 1.5
        or best.pick.get("analog_tenths", False)
        or best.pick.get("suspected_clipped", False)
        or short_reading
        or conflicting_readings
    )

    print(
        f"[OCR-RECOVERY] "
        f"value={best.value} "
        f"level={best.odo.get('level')} "
        f"strength={best.strength():.3f} "
        f"short={short_reading} "
        f"conflict={conflicting_readings} "
        f"trigger={needs_recovery}",
        flush=True,
    )

    if needs_recovery:
        region_trials(
            trials, oriented, recognize, native if source is not None else None
        )

        recover_unselected_km_window(trials, oriented, recognize)

        retry_short_drum(choose(trials), trials, oriented, recognize)

        best = choose(trials)

    validation_trials = list(trials)
    try:
        best = experimental_selection(best, trials, oriented, enhance, lighting, recognize)
        if os.getenv("OCR_EXPERIMENTAL_RANKING", "0") == "1":
            from analysis.targeted_recovery import recover_display
            best = recover_display(best, trials, oriented, recognize, recovered_trial)
    except Exception as exc:
        print(f"[OCR-EXPERIMENTAL-ERROR] {type(exc).__name__}: {exc}", flush=True)
    validate(best, validation_trials if any(best is t for t in validation_trials) else trials)

    print(
        f"[OCR-CROPPED-CHECK] value={best.value} "
        f"level={best.odo.get('level')} "
        f"confidence={best.odo.get('confidence')}",
        flush=True,
    )

    def run_trial_shadow_pool(extra=None):
        if os.getenv("OCR_VISUAL_SHADOW", "0") != "1":
            return
        candidates = []
        for trial in trials:
            if trial.value is None or not trial.provenance:
                continue
            if trial.family == "full":
                frame, error = resolve_full_trial_frame(img, trial)
                direct = False
            elif trial.family == "adaptive":
                frame = enhance(oriented(trial.orientation), lighting)
                error = None if trial.provenance.get("image_dimensions") == {"height": int(frame.shape[0]), "width": int(frame.shape[1])} else "frame_dimension_mismatch"
                direct = False
            else:
                frame = trial.visual_image if trial.family in ("deskew", "region") else None
                error = None if frame is not None else "provenance_unavailable"
                direct = trial.visual_window_is_direct
            if error or frame is None:
                print(f"[OCR-VISUAL-CANDIDATE-SKIP] trial={trial.name} reason={error}", flush=True)
                continue
            box = (trial.pick or {}).get("box", ())
            candidates.append({"key": trial.name, "valid": True, "reading": trial.value,
                "trialName": trial.name, "image": frame, "detections": trial.detections,
                "provenance": trial.provenance, "directWindow": direct,
                "box_signature": tuple(np.asarray(box).ravel().round(1)) if len(box) else (),
                "displayFamily": "all"})
        if extra:
            candidates.append(extra)
        result = run_visual_shadow_candidates(candidates, legacy_key=best.name)
        print(f"[OCR-VISUAL-CANDIDATE-SUMMARY] collected={len(candidates)} verified={len(result['results'])} duplicates={result['duplicates']} budgetSkips={result['budgetSkips']} pairs={result['pairs']}", flush=True)

    # Cropped odometer recovery fallback.
    if (
        best.value is None
        or best.odo.get("level") == "low"
        or best.odo.get("confidence", 0) < 0.70
    ):
        print("[OCR-CROPPED-TRIGGER] Recovery started", flush=True)

        original_trial = next(
            (
                t for t in trials
                if t.family == "full" and t.orientation == 0
            ),
            None,
        )

        if original_trial is not None:
            print(
                f"[OCR-CROPPED-INPUT] detections={original_trial.detections}",
                flush=True,
            )

            crop_diagnostics = {}
            cropped_result = read_cropped_odometer(
                img,
                original_trial.detections,
                recognize,
                diagnostics=crop_diagnostics,
            )

            if cropped_result is not None:
                if os.getenv("OCR_VISUAL_SHADOW", "0") == "1" and crop_diagnostics.get("image") is not None:
                    cropped_fields = cropped_result[1] if isinstance(cropped_result, tuple) and len(cropped_result) > 1 else {}
                    cropped_odo = cropped_fields.get("odometer") or {}
                    crop_candidate = {"key": "cropped_recovery", "valid": True,
                        "reading": cropped_odo.get("value"), "trialName": "cropped_recovery",
                        "image": crop_diagnostics["image"], "detections": original_trial.detections,
                        "provenance": {
                            "available": True, "image_dimensions": crop_diagnostics["image_dimensions"],
                            "frame_id": "cropped_recovery", "parent_frame_id": "source:decoded_image",
                            "orientation": 0, "coordinate_space": "rectified_crop_local",
                            "preprocessing": "crop_region",
                        }, "directWindow": True, "box_signature": (), "displayFamily": "all"}
                    run_trial_shadow_pool(crop_candidate)
                return cropped_result

            print("[OCR-CROPPED-FAILED] No valid reading", flush=True)
        else:
            print("[OCR-CROPPED-FAILED] No original trial", flush=True)
    else:
        print("[OCR-CROPPED-SKIP] Existing reading retained", flush=True)

        # Experimental visual verification.
    # Do not modify the selected OCR result.
    if os.getenv("OCR_VISUAL_SHADOW", "0") == "1" and best.value is not None:
        run_trial_shadow_pool()
    elif best.value is not None:
        print(
            f"[OCR-VISUAL-SHADOW-SKIP] trial={best.name} family={best.family} "
            "reason=unsupported_trial_family",
            flush=True,
        )

    return best.detections, best.fields, best.name
