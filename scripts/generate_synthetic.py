#!/usr/bin/env python3
"""Generate labeled synthetic digital and rolling-wheel odometer crops."""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


SEGMENTS = {
    "0": "abcfed", "1": "bc", "2": "abged", "3": "abgcd",
    "4": "fgbc", "5": "afgcd", "6": "afgecd", "7": "abc",
    "8": "abcdefg", "9": "abfgcd",
}


def seven_segment(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int,
                  digit: str, color: tuple[int, int, int], thickness: int) -> None:
    t = thickness
    boxes = {
        "a": (x + t, y, x + w - t, y + t),
        "g": (x + t, y + h // 2 - t // 2, x + w - t, y + h // 2 + (t + 1) // 2),
        "d": (x + t, y + h - t, x + w - t, y + h),
        "f": (x, y + t, x + t, y + h // 2),
        "b": (x + w - t, y + t, x + w, y + h // 2),
        "e": (x, y + h // 2, x + t, y + h - t),
        "c": (x + w - t, y + h // 2, x + w, y + h - t),
    }
    for key in SEGMENTS[digit]:
        draw.rounded_rectangle(boxes[key], radius=max(1, t // 3), fill=color)


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSansMono.ttf", "consola.ttf", "LiberationMono-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def random_reading(rng: random.Random) -> str:
    whole_len = rng.randint(3, 6)
    whole = str(rng.randint(10 ** (whole_len - 1), 10 ** whole_len - 1))
    places = rng.choices([0, 1, 2], weights=[0.15, 0.75, 0.10])[0]
    if places == 0:
        return whole
    return whole + "." + "".join(str(rng.randrange(10)) for _ in range(places))


def render_digital(reading: str, rng: random.Random) -> Image.Image:
    cell_w, cell_h, gap = 42, 76, 8
    width = 22 + len(reading) * (cell_w + gap) + 12
    image = Image.new("RGB", (width, 116), (36, 44, 42))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((6, 12, width - 6, 104), radius=8, fill=(18, 25, 23), outline=(99, 108, 99), width=2)
    x = 15
    for char in reading:
        if char == ".":
            draw.ellipse((x + 1, 82, x + 9, 90), fill=(115, 238, 164))
            x += 13
            continue
        seven_segment(draw, x, 22, cell_w - 5, cell_h, char,
                      rng.choice([(136, 245, 168), (164, 255, 181), (120, 222, 151)]), 7)
        x += cell_w + gap
    return image


def render_mechanical(reading: str, rng: random.Random) -> Image.Image:
    cell_w, cell_h, gap = 43, 74, 2
    width = 20 + len(reading) * (cell_w + gap) + 14
    image = Image.new("RGB", (width, 112), rng.choice([(182, 179, 157), (159, 160, 145), (203, 197, 174)]))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((7, 11, width - 7, 101), radius=6, fill=(27, 30, 27), outline=(217, 214, 196), width=3)
    x = 13
    digit_index = 0
    font = _font(53)
    for char in reading:
        if char == ".":
            draw.ellipse((x + 4, 84, x + 10, 90), fill=(225, 62, 42))
            x += 13
            continue
        draw.rectangle((x, 17, x + cell_w, 95), fill=(235, 232, 211), outline=(48, 48, 42), width=1)
        # Neighboring faint numerals mimic a wheel passing between indexed values.
        previous = str((int(char) - 1) % 10)
        following = str((int(char) + 1) % 10)
        for neighbor, yy in ((previous, 10), (following, 82)):
            draw.text((x + 7, yy), neighbor, font=_font(22), fill=(163, 160, 144))
        draw.rectangle((x, 39, x + cell_w, 75), fill=(246, 242, 218))
        draw.text((x + 2, 29), char, font=font, fill=(17, 19, 17), stroke_width=1)
        draw.line((x, 39, x + cell_w, 39), fill=(83, 82, 72), width=1)
        draw.line((x, 75, x + cell_w, 75), fill=(83, 82, 72), width=1)
        x += cell_w + gap
        digit_index += 1
    return image


def augment(image: Image.Image, rng: random.Random) -> Image.Image:
    image = image.rotate(rng.uniform(-3.5, 3.5), resample=Image.Resampling.BICUBIC,
                        expand=False, fillcolor=(rng.randrange(190, 246),) * 3)
    if rng.random() < 0.6:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.7, 1.3))
    if rng.random() < 0.55:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.1, 1.0)))
    draw = ImageDraw.Draw(image, "RGBA")
    if rng.random() < 0.3:
        x = rng.randrange(max(1, image.width // 4), image.width)
        draw.line((x, 0, min(image.width, x + rng.randint(8, 30)), image.height),
                  fill=(255, 255, 255, rng.randint(20, 75)), width=rng.randint(2, 8))
    return image


def generate(output: Path, count: int, groups: int, seed: int) -> Path:
    if count < groups * 2 or groups < 3:
        raise ValueError("Use at least 3 style groups and 2 samples per group")
    output.mkdir(parents=True, exist_ok=True)
    image_dir = output / "images"
    image_dir.mkdir(exist_ok=True)
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        group_number = i % groups
        style = "mechanical" if (group_number % 2 == 0) else "digital"
        reading = random_reading(rng)
        image = render_mechanical(reading, rng) if style == "mechanical" else render_digital(reading, rng)
        image = augment(image, rng)
        rel = Path("images") / f"synthetic_{i:07d}.png"
        image.save(output / rel)
        rows.append({"path": rel.as_posix(), "reading": reading,
                     "group_id": f"synthetic_{style}_family_{group_number:03d}",
                     "display_type": style, "source": "synthetic"})
    manifest = output / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--groups", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()
    print(generate(args.output, args.count, args.groups, args.seed))


if __name__ == "__main__":
    main()
