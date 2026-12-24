"""Render approved box evidence for relabeling, never a derived corner target."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    rows = json.loads((args.run / 'approved_manifest.json').read_text())
    index = {}
    for path in (root / 'dataset').rglob('*'):
        if path.is_file() and path.suffix.lower() in ('.jpg', '.jpeg', '.png'):
            index.setdefault(path.name.lower(), []).append(path)
    canvas = Image.new('RGB', (1200, 960), 'white')
    rendered = []
    for row in rows:
        name = Path(row['image']).name
        candidates = [Path(row['image'])] + index.get(name.lower(), [])
        path = next((p for p in candidates if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == row['sha256']), None)
        if path is None:
            continue
        with Image.open(path) as src:
            image = ImageOps.exif_transpose(src).convert('RGB')
        a = row['annotation']
        box = a.get('bbox_xyxy', a.get('bbox'))
        if not box:
            continue
        ImageDraw.Draw(image).rectangle(box, outline='orange', width=max(2, image.width // 180))
        image.thumbnail((390, 265))
        i = len(rendered)
        x, y = (i % 3) * 400, (i // 3) * 320
        canvas.paste(image, (x + (400-image.width)//2, y + 30))
        draw = ImageDraw.Draw(canvas)
        draw.text((x+8, y+5), name + ' | approved box', fill='black')
        draw.text((x+8, y+297), 'Corners unknown: requires human relabeling', fill='red')
        rendered.append({'image': str(path), 'sha256': row['sha256'], 'geometry': 'approved_axis_aligned_box_only'})
        if len(rendered) == 9:
            break
    canvas.save(args.run / 'approved_box_review.jpg')
    (args.run / 'overlay_manifest.json').write_text(json.dumps(rendered, indent=2))
    print('Rendered', len(rendered), 'approved box examples')


if __name__ == '__main__':
    main()
