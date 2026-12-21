
"""Reconstruct candidate odometer displays for visual verification."""

import re

import cv2
import numpy as np

from analysis.digit_templates import get_digit_templates


CELL_WIDTH = 40
CELL_HEIGHT = 64


def parse_candidate_reading(reading):
    """Preserve digits, leading zeros and decimal position."""

    text = str(reading).strip()

    if not re.fullmatch(r"\d{3,7}(?:\.\d)?", text):
        return None

    decimal_position = None

    if "." in text:
        decimal_position = text.index(".")

    digits = text.replace(".", "")

    if not 3 <= len(digits) <= 7:
        return None

    return {
        "text": text,
        "digits": digits,
        "digitCount": len(digits),
        "decimalPosition": decimal_position,
        "hasDecimal": decimal_position is not None,
    }


def select_reference_template(
    digit,
    family="mechanical",
    template_index=0,
):
    """Select a reference template for one digit."""

    library = get_digit_templates(family)

    templates = library.get(digit, [])

    if not templates:
        return None

    index = template_index % len(templates)

    return templates[index]["image"].copy()


def render_digit_cell(
    digit_mask,
    background=0,
    foreground=255,
    width=CELL_WIDTH,
    height=CELL_HEIGHT,
):
    """Render a normalized digit into a display cell."""

    if digit_mask is None:
        return None

    canvas = np.full(
        (height, width),
        background,
        dtype=np.uint8,
    )

    mask_h, mask_w = digit_mask.shape[:2]

    scale = min(
        (width - 4) / mask_w,
        (height - 4) / mask_h,
    )

    new_w = max(1, int(round(mask_w * scale)))
    new_h = max(1, int(round(mask_h * scale)))

    mask = cv2.resize(
        digit_mask,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST,
    )

    x = (width - new_w) // 2
    y = (height - new_h) // 2

    region = canvas[y:y + new_h, x:x + new_w]

    region[mask > 127] = foreground

    return canvas


def reconstruct_display(
    reading,
    family="mechanical",
    decimal_mode="auto",
    template_index=0,
    selected_templates=None,
    invert=False,
):
    """Reconstruct a candidate display from reference masks."""

    parsed = parse_candidate_reading(reading)

    if parsed is None:
        return None

    if family not in ("mechanical", "digital"):
        raise ValueError(
            f"Unsupported display family: {family}"
        )

    if decimal_mode == "auto":

        if not parsed["hasDecimal"]:
            decimal_mode = "none"

        elif family == "mechanical":
            decimal_mode = "wheel"

        else:
            decimal_mode = "point"

    if decimal_mode not in ("none", "wheel", "point"):
        raise ValueError(
            f"Unsupported decimal mode: {decimal_mode}"
        )

    if parsed["hasDecimal"] and decimal_mode == "none":
        return None

    if not parsed["hasDecimal"] and decimal_mode != "none":
        return None

    if decimal_mode == "wheel" and family != "mechanical":
        return None

    digits = parsed["digits"]

    if selected_templates is not None:
        if len(selected_templates) != len(digits):
            return None

    background = 255 if invert else 0
    foreground = 0 if invert else 255

    cells = []
    masks = []
    cell_positions = []

    current_x = 0

    for index, digit in enumerate(digits):

        if selected_templates is not None:

            mask = selected_templates[index]

            if mask is None or mask.shape != (48, 32):
                return None

            mask = mask.copy()

        else:

            mask = select_reference_template(
                digit,
                family,
                template_index,
            )

        if mask is None:
            return None

        cell_bg = background
        cell_fg = foreground

        is_decimal_wheel = (
            decimal_mode == "wheel"
            and index == len(digits) - 1
        )

        if is_decimal_wheel:
            cell_bg, cell_fg = cell_fg, cell_bg

        cell = render_digit_cell(
            mask,
            background=cell_bg,
            foreground=cell_fg,
        )

        if cell is None:
            return None

        cells.append(cell)
        masks.append(mask)

        cell_positions.append({
            "index": index,
            "digit": digit,
            "x1": current_x,
            "x2": current_x + CELL_WIDTH,
            "decimalWheel": is_decimal_wheel,
        })

        current_x += CELL_WIDTH

        if (
            decimal_mode == "point"
            and index + 1 == parsed["decimalPosition"]
        ):

            point_width = 12

            point_cell = np.full(
                (CELL_HEIGHT, point_width),
                background,
                dtype=np.uint8,
            )

            cv2.circle(
                point_cell,
                (point_width // 2, CELL_HEIGHT - 10),
                3,
                foreground,
                -1,
            )

            cells.append(point_cell)

            current_x += point_width

    reconstructed = np.concatenate(
        cells,
        axis=1,
    )

    return {
        "reading": parsed["text"],
        "digits": digits,
        "digitCount": parsed["digitCount"],
        "family": family,
        "decimalMode": decimal_mode,
        "decimalPosition": parsed["decimalPosition"],
        "image": reconstructed,
        "digitMasks": masks,
        "cellPositions": cell_positions,
        "width": reconstructed.shape[1],
        "height": reconstructed.shape[0],
    }


def resize_reconstruction(reconstruction, target_image):
    """Resize a reconstructed display to target dimensions."""

    if reconstruction is None:
        return None

    if target_image is None or target_image.size == 0:
        return None

    height, width = target_image.shape[:2]

    return cv2.resize(
        reconstruction["image"],
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )


def generate_reconstruction_variants(
    reading,
    family="all",
    max_variants=12,
):
    """Generate bounded reconstruction alternatives."""

    if family == "all":
        families = ("mechanical", "digital")
    elif family in ("mechanical", "digital"):
        families = (family,)
    else:
        raise ValueError(
            f"Unsupported display family: {family}"
        )

    if max_variants <= 0:
        return []

    variants = []

    for display_family in families:

        for template_index in (0, 10, 20):

            for invert in (False, True):

                result = reconstruct_display(
                    reading,
                    family=display_family,
                    template_index=template_index,
                    invert=invert,
                )

                if result is None:
                    continue

                variants.append(result)

                if len(variants) >= max_variants:
                    return variants

    return variants
