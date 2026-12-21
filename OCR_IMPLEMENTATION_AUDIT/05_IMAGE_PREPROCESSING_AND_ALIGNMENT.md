# Preprocessing and alignment

Audit method: read-only static analysis of local workspace. No service startup, dependency changes, model downloads, inference or training. Default-enabled source paths are distinguished from optional callers; the live process environment and deployed command were not inspected. Full-text machine inspection is not equivalent to human semantic review. Structural inventory rows include operations, exits and nested branches, including test and backup code; they are not independent validated business rules. See coverage and function index for exact scope. No accuracy or latency claim is inferred from code alone.

Main decode uses OpenCV IMREAD_COLOR, then width-only aspect-preserving INTER_AREA resize; no explicit Pillow EXIF transpose. OpenCV decoder orientation behavior depends on installed build and embedded metadata; explicit EXIF correction cannot be claimed. No universal minimum resolution gate exists at decoding.

Day/night gamma LUTs are 1.6/0.58; mean gray <75 selects night. Enhancement: LAB L-channel CLAHE 8×8, clip 2.5 day /3 night; Gaussian sigma 2; unsharp weights 1.45,-0.45. These produce conditional additional candidates, not unconditional replacements of the original input.

Default cardinal rotation ordering is original, clockwise 90, counterclockwise 90, 180; early success can stop search. Weak reading triggers chosen-orientation enhancement, then center 15–85% crop, estimated fine deskew and 1.75× analog enhancement. Angle estimation uses inner 20–80%, CLAHE 2.5/4×4, 25×7 blackhat, Otsu, external contours, minAreaRect; area ≥1.5%, aspect 2.2–7.5, absolute angle ≤40; largest eligible area wins. rotate_bound skips |angle|<0.5; otherwise cubic affine with replicated borders and enlarged canvas.

V2 analog helper additionally tries estimated angle if |angle|≥2, zero and ±25/±12, deduplicated within 4 degrees; at most six attempts. Rank is (has odometer, upright dial anchor score, confidence); early exit requires anchor≥1 and confidence≥.92. This helper differs from default reliability deskew and is not evidence that default runs all fallback angles.

Perspective rectification exists in reliability.rectify_candidate, cropped_odometer.crop_region and decimal_wheel._extract_wheel_core. It depends on an OCR quadrilateral; it cannot recover a missed display by itself. Hough transforms, explicit model-based global orientation classification and universal perspective accuracy are not established by the reviewed default path.


analog_deskew.py:33-81
```python
def estimate_drum_tilt_angle(dial_crop: np.ndarray) -> Optional[float]:
    """
    Estimates the tilt angle (in degrees, [-40, 40]) of the rectangular mechanical
    odometer window inside an analog speedometer crop.
    """
    h, w = dial_crop.shape[:2]
    if h < 40 or w < 40:
        return None

    # Focus on the inner 60% of the dial where the odometer drum window sits
    inner = dial_crop[int(h * 0.20):int(h * 0.80), int(w * 0.20):int(w * 0.80)]
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    norm = clahe.apply(gray)

    # Highlight dark drum bezel / window slot using blackhat + Otsu threshold
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    blackhat = cv2.morphologyEx(norm, cv2.MORPH_BLACKHAT, kernel)
    _, thresh = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_angle: Optional[float] = None
    best_score = 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (inner.shape[0] * inner.shape[1] * 0.015):
            continue
        (_, _), (rw, rh), raw_angle = cv2.minAreaRect(cnt)
        if rw < 1 or rh < 1:
            continue
        long_side = max(rw, rh)
        short_side = min(rw, rh)
        aspect = long_side / short_side
        if not (2.2 <= aspect <= 7.5):
            continue

        # Convert OpenCV minAreaRect angle to deskew angle in [-45, 45]
        angle = raw_angle if rw >= rh else raw_angle + 90.0
        if angle > 45.0:
            angle -= 90.0
        elif angle < -45.0:
            angle += 90.0

        if abs(angle) <= 40.0 and area > best_score:
            best_score = area
            best_angle = round(angle, 1)

    return best_angle
```


analysis/reliability.py:263-330
```python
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
```


analysis/cropped_odometer.py:173-227
```python
def recognize_variants(crop, recognize):
    if crop is None or crop.size == 0:
        return []

    gray = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2GRAY,
    )

    enhanced = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(6, 2),
    ).apply(gray)

    binary = cv2.threshold(
        enhanced,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )[1]

    variants = [
        crop,
        cv2.cvtColor(
            enhanced,
            cv2.COLOR_GRAY2BGR,
        ),
        cv2.cvtColor(
            binary,
            cv2.COLOR_GRAY2BGR,
        ),
    ]

    output = recognize(variants)

    if output is None:
        return []

    texts = getattr(output, "txts", None)
    scores = getattr(output, "scores", None)

    if texts is None or scores is None:
        return []

    readings = []

    for text, score in zip(texts, scores):
        readings.append(
            (
                str(text).strip(),
                float(score),
            )
        )

    return readings
```


## Additional reviewed rules

reliability.py:333-543 bounds region proposals to3, each raw+CLAHE2.0/6×2, with Otsu if gray std<35 and Gaussian adaptive threshold block21,C5 for short/clipped/review candidates. Thus this batch has≤12 crop images. Non-dial picked polygons at12–45° and4–6 digits get perspective crops with padding(0,0),(.25,.05),(.40,.05). Mechanical boundary recovery uses(0,.20),(−.12,.20),(−.17,.25); other aspect/short conditions select alternate padding. See exact CSV/source branches.

additional_recovery/digital_recovery.py:28-63 (opt-in): normalize spaced thousands, clipped k/km suffix, permit3-digit only with ODO/TOTAL. Upscale height<120 by≤3 toward260 high; Gaussian background sigma=max(5,min dimension×.18), divide by max(background,12),×128, CLAHE2.8/6×2, and inverse variant. mechanical_recovery.py:21-51 (opt-in): remove whitespace; optional leading U/O/0 correction to0 for five following digits; slash token extraction;5–7 digits with optional km; raw,CLAHE2.5/6×2,illumination normalization sigma=max(5,min dimension×.25),denominator≥14,×120,median3 CLAHE variants. These scoped substitutions must not be generalized to all OCR text.

digit_segmentation.py:8-81 (optional visual verification): CLAHE2/4×4,Gaussian3×3,Otsu plus inverse; normalize foreground glyph with aspect preservation to32×48 with six pixels reserved, nearest interpolation; reject width<2 or height<3. visual_verification.py:25-28 provisional similarity .72,margin.08,display.78,max24 segmentation evaluations. Adaptive layout uses Sobel/connected components; its presence is not unconditional production segmentation.

