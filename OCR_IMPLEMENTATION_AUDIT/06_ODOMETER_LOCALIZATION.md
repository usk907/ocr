# Localization

Audit method: read-only static analysis of local workspace. No service startup, dependency changes, model downloads, inference or training. Default-enabled source paths are distinguished from optional callers; the live process environment and deployed command were not inspected. Full-text machine inspection is not equivalent to human semantic review. Structural inventory rows include operations, exits and nested branches, including test and backup code; they are not independent validated business rules. See coverage and function index for exact scope. No accuracy or latency claim is inferred from code alone.

Default localization starts with RapidOCR text polygons and semantic numeric eligibility, not a YOLO odometer proposal. Labels, distance units, dial tick context, position, digit count and decimal evidence separate readings from clock/speed/trip. It is heuristic and can fail on coincidental valid numbers. Region trials add padded/rectified OCR crops and recognition-only calls; native-resolution recovery is conditional on retained source.

V2 optional display detector letterboxes to 640×640 filled with 114, scale 1/255 RGB; output must be [1,5,N]. Detection threshold .35; reject nonfinite values and boxes <8×5; NMS .45; retain top three, recognize at most two display crops. Crop padding 12% horizontal,25% vertical; scaling ≤3 and long side≤960. Display annotation requires ≥.8 OCR box area overlap. Detector confidence supports a candidate, never proves odometer identity. An analog fallback uses top display with 15% padding or center 15–85%.

Track transform provenance through rotation, crop, padding, perspective and resize; source and local coordinates must not be mixed. Candidate regions are capped at two. No separate learned dashboard/instrument cluster classifier was established in the default route.


analysis/detector.py:30-52
```python
    def decode(out, w, h, sx, sy, x, y, threshold):
        a = np.asarray(out)
        if a.ndim != 3 or a.shape[0] != 1 or a.shape[1] != 5:
            raise ValueError(f"Unexpected detector output {a.shape}")
        boxes, scores = [], []
        for cx, cy, bw, bh, score in a[0].T:
            if not np.isfinite([cx, cy, bw, bh, score]).all() or score < threshold:
                continue
            l = max(0, int((cx - bw / 2 - x) / sx))
            t = max(0, int((cy - bh / 2 - y) / sy))
            r = min(w, int(np.ceil((cx + bw / 2 - x) / sx)))
            b = min(h, int(np.ceil((cy + bh / 2 - y) / sy)))
            if r - l < 8 or b - t < 5:
                continue
            boxes.append([l, t, r - l, b - t])
            scores.append(float(score))
        if not boxes:
            return []
        ids = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.45)
        return [
            {"box": boxes[i], "score": scores[i]}
            for i in sorted(np.asarray(ids).reshape(-1), key=lambda i: -scores[i])[:3]
        ]
```


analysis/reliability.py:171-238
```python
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
```


analysis/pipeline.py:69-98
```python
def candidate_regions(groups, image, limit=2):
    """Crop high-value candidate display regions from the original image."""
    h, w = image.shape[:2]
    ranked = []
    for g in groups:
        if not any((p := parse_reading(c['text'])) and (len(p['digits'].split('.')[0]) >= 4 or p['field']) for c in g['candidates']):
            continue
        xs, ys = zip(*g['originalBox'])
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        y_center = (min(ys) + max(ys)) / 2.0
        if min(bw, bh) < 2 or (h > 0 and y_center / h > 0.78):
            continue
        x1 = max(0, int(min(xs) - bw * 0.25))
        x2 = min(w, int(max(xs) + bw * 0.25 + 1))
        y1 = max(0, int(min(ys) - bh * 0.65))
        y2 = min(h, int(max(ys) + bh * 0.65 + 1))
        if x2 <= x1 or y2 <= y1:
            continue
        ranked.append((max(c['maxRecognitionScore'] for c in g['candidates']), x1, y1, x2, y2))
    for _, x1, y1, x2, y2 in sorted(ranked, reverse=True)[:limit]:
        crop = image[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        scale = min(3.0, 960 / max(ch, cw))
        resized = cv2.resize(
            crop,
            (max(1, round(cw * scale)), max(1, round(ch * scale))),
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        )
        yield resized, (x1, y1, cw, ch)
```
