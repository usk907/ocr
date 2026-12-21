
"""Reference digit templates for odometer verification."""

from functools import lru_cache

import cv2
import numpy as np

from analysis.digit_segmentation import normalize_digit


DIGITS = "0123456789"

TEMPLATE_WIDTH = 32
TEMPLATE_HEIGHT = 48


MECHANICAL_FONTS = (
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_PLAIN,
)


SEVEN_SEGMENT_MAP = {
    "0": "abcdef",
    "1": "bc",
    "2": "abdeg",
    "3": "abcdg",
    "4": "bcfg",
    "5": "acdfg",
    "6": "acdefg",
    "7": "abc",
    "8": "abcdefg",
    "9": "abcdfg",
}


def render_mechanical_digit(
    digit,
    font,
    thickness=2,
    stretch=1.0,
):
    """Generate a mechanical-style digit mask."""

    canvas = np.zeros(
        (100, 100),
        dtype=np.uint8,
    )

    scale = 2.0

    (text_w, text_h), baseline = cv2.getTextSize(
        digit,
        font,
        scale,
        thickness,
    )

    x = max(0, (100 - text_w) // 2)
    y = (100 + text_h) // 2

    cv2.putText(
        canvas,
        digit,
        (x, y),
        font,
        scale,
        255,
        thickness,
        cv2.LINE_AA,
    )

    _, canvas = cv2.threshold(
        canvas,
        127,
        255,
        cv2.THRESH_BINARY,
    )

    points = cv2.findNonZero(canvas)

    if points is None:
        return None

    x, y, w, h = cv2.boundingRect(points)

    glyph = canvas[y:y + h, x:x + w]

    new_w = max(2, int(round(w * stretch)))

    glyph = cv2.resize(
        glyph,
        (new_w, h),
        interpolation=cv2.INTER_NEAREST,
    )

    return normalize_digit(
        glyph,
        TEMPLATE_WIDTH,
        TEMPLATE_HEIGHT,
    )


def render_seven_segment_digit(
    digit,
    thickness=5,
    gap=2,
    slant=0.0,
):
    """Generate a seven-segment digital digit."""

    canvas = np.zeros(
        (80, 48),
        dtype=np.uint8,
    )

    t = thickness
    g = gap

    segments = {
        "a": ((8 + g, 4), (39 - g, 4 + t)),
        "b": ((39 - t, 10 + g), (39, 36 - g)),
        "c": ((39 - t, 43 + g), (39, 70 - g)),
        "d": ((8 + g, 72 - t), (39 - g, 72)),
        "e": ((8, 43 + g), (8 + t, 70 - g)),
        "f": ((8, 10 + g), (8 + t, 36 - g)),
        "g": ((8 + g, 38 - t // 2),
              (39 - g, 38 + t // 2)),
    }

    for segment in SEVEN_SEGMENT_MAP[digit]:

        start, end = segments[segment]

        cv2.rectangle(
            canvas,
            start,
            end,
            255,
            -1,
        )

    if slant != 0:

        matrix = np.float32([
            [1, slant, -slant * 40],
            [0, 1, 0],
        ])

        canvas = cv2.warpAffine(
            canvas,
            matrix,
            (48, 80),
            flags=cv2.INTER_NEAREST,
        )

    return normalize_digit(
        canvas,
        TEMPLATE_WIDTH,
        TEMPLATE_HEIGHT,
    )


def build_mechanical_templates():
    """Build multiple mechanical templates per digit."""

    library = {}

    for digit in DIGITS:

        templates = []

        for font in MECHANICAL_FONTS:
            for thickness in (2, 3, 4):
                for stretch in (0.8, 1.0, 1.2):

                    image = render_mechanical_digit(
                        digit,
                        font,
                        thickness,
                        stretch,
                    )

                    if image is None:
                        continue

                    templates.append({
                        "digit": digit,
                        "family": "mechanical",
                        "image": image,
                        "font": font,
                        "thickness": thickness,
                        "stretch": stretch,
                    })

        library[digit] = templates

    return library


def build_digital_templates():
    """Build seven-segment templates per digit."""

    library = {}

    for digit in DIGITS:

        templates = []

        for thickness in (3, 5, 7):
            for gap in (1, 2, 3):
                for slant in (-0.08, 0.0, 0.08):

                    image = render_seven_segment_digit(
                        digit,
                        thickness,
                        gap,
                        slant,
                    )

                    if image is None:
                        continue

                    templates.append({
                        "digit": digit,
                        "family": "digital",
                        "image": image,
                        "thickness": thickness,
                        "gap": gap,
                        "slant": slant,
                    })

        library[digit] = templates

    return library


@lru_cache(maxsize=3)
def get_digit_templates(family="all"):
    """Return cached templates to avoid repeated generation."""

    if family == "mechanical":
        return build_mechanical_templates()

    if family == "digital":
        return build_digital_templates()

    if family != "all":
        raise ValueError(
            f"Unsupported display family: {family}"
        )

    mechanical = get_digit_templates("mechanical")
    digital = get_digit_templates("digital")

    return {
        digit: mechanical[digit] + digital[digit]
        for digit in DIGITS
    }


def template_statistics():
    """Return template library statistics."""

    mechanical = get_digit_templates("mechanical")
    digital = get_digit_templates("digital")

    mechanical_count = sum(
        len(items) for items in mechanical.values()
    )

    digital_count = sum(
        len(items) for items in digital.values()
    )

    return {
        "digits": len(DIGITS),
        "mechanicalTemplates": mechanical_count,
        "digitalTemplates": digital_count,
        "totalTemplates": (
            mechanical_count + digital_count
        ),
        "templateWidth": TEMPLATE_WIDTH,
        "templateHeight": TEMPLATE_HEIGHT,
    }
