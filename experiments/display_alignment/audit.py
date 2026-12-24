"""Read-only eligibility audit. Never promote proposals or invent corner labels."""
import argparse
import collections
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / 'training' / 'display_alignment' / datetime.now(timezone.utc).strftime('v%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True, exist_ok=False)
    records, sources = [], []
    for relative in ('training/odometer_annotations.json', 'training/annotations/annotations.json',
                     'training/annotations/detector_annotations.json'):
        path = root / relative
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        rows = data.get('annotations', data.get('items', []))
        rows = list(rows.values()) if isinstance(rows, dict) else rows
        sources.append({'path': relative, 'sha256': digest(path), 'rows': len(rows)})
        for row in rows:
            approved = ((row.get('approved') is True and row.get('status') == 'approved') or
                        (row.get('approved_by_human') is True and row.get('annotation_status') == 'approved'))
            if not approved:
                continue
            records.append({'source': relative, 'image': row.get('image', row.get('file')),
                            'sha256': row.get('sha256'), 'annotation': row,
                            'corners': row.get('quad_xy'), 'coordinate_frame': 'EXIF-transposed',
                            'reason': 'corner_order_requires_review' if row.get('quad_xy') else
                            'axis_aligned_box_without_exact_saved_corner_transform'})
    dbpath = root / 'Odometer_Annotation_Studio/data/annotations.sqlite3'
    if dbpath.exists():
        with sqlite3.connect(dbpath.as_uri() + '?mode=ro', uri=True) as db:
            db.row_factory = sqlite3.Row
            rows = [dict(r) for r in db.execute('SELECT * FROM images')]
            meta = {r['key']: json.loads(r['value']) for r in db.execute('SELECT * FROM meta')}
        sources.append({'path': str(dbpath.relative_to(root)), 'rows': len(rows),
                        'logical_snapshot_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()})
        for row in rows:
            a = json.loads(row['annotation'])
            if a.get('human_verified') is not True or a.get('status') != 'completed':
                continue
            records.append({'source': str(dbpath.relative_to(root)), 'image': str(Path(meta.get('dataset_root', '')) / row['path']),
                            'sha256': row['sha'], 'annotation': a, 'corners': a.get('polygon'),
                            'coordinate_frame': 'raw_before_EXIF',
                            'reason': 'approved_hard_negative' if a.get('hard_negative') else
                            'corner_order_requires_review' if a.get('polygon') else
                            'axis_aligned_box_without_exact_saved_corner_transform'})
    counts = dict(collections.Counter(r['reason'] for r in records))
    (out / 'approved_manifest.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    (out / 'relabel_queue.json').write_text(json.dumps([r for r in records if r['reason'] != 'approved_hard_negative'], indent=2), encoding='utf-8')
    report = {'sources': sources, 'approved_records': len(records), 'unique_approved_hashes': len({r['sha256'] for r in records}),
              'counts': counts, 'training_started': False,
              'test_evaluated': False, 'metrics': None,
              'status': 'blocked_pending_corner_labels_and_pilot_review',
              'note': 'Boxes cannot identify physical corners; cyclic polygons alone do not establish corrected reading orientation.'}
    (out / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(out), **report}, indent=2))


if __name__ == '__main__':
    main()
