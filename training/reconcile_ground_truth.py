"""Reconcile existing human-reviewed evidence by image SHA-256 without editing annotations."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import sqlite3
import time

ROOT = Path(__file__).resolve().parents[1]


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def json_data(path):
    return json.loads(path.read_text(encoding='utf-8'))


def decimal_value(value):
    try:
        result = Decimal(str(value).strip().replace(',', ''))
        return result if result.is_finite() and result >= 0 else None
    except InvalidOperation:
        return None


def resolve_reading(evidence):
    values = set()
    digits = set()
    units = set()
    absent = False
    for label in evidence:
        absent |= label.get('hard_negative', False)
        value = decimal_value(label.get('mileage'))
        if value is not None:
            values.add(value)
        if label.get('digits'):
            digits.add(label['digits'])
        if label.get('unit') not in (None, '', 'unknown'):
            units.add(label['unit'])
    if len(values) > 1 or len(digits) > 1 or len(units) > 1 or (absent and (values or digits)):
        return {'status': 'conflicting_verified_evidence', 'reading': None, 'digits': None, 'unit': None}
    return {
        'status': 'verified_negative' if absent else 'verified_numeric' if values else 'unlabeled',
        'reading': format(next(iter(values)), 'f') if values else None,
        'digits': next(iter(digits)) if digits else None,
        'unit': next(iter(units)) if units else None,
    }


def group_images(image_hashes, links):
    parent = {digest: digest for digest in image_hashes}

    def find(digest):
        while parent[digest] != digest:
            parent[digest] = parent[parent[digest]]
            digest = parent[digest]
        return digest

    for hashes in links.values():
        hashes = [digest for digest in hashes if digest in parent]
        if hashes:
            first = find(hashes[0])
            for digest in hashes[1:]:
                parent[find(digest)] = first
    components = defaultdict(list)
    for digest in parent:
        components[find(digest)].append(digest)
    assignments = {}
    for members in components.values():
        group = hashlib.sha256(''.join(sorted(members)).encode()).hexdigest()[:16]
        assignments.update({digest: group for digest in members})
    return assignments


def reconcile(root, verify_images):
    manifest = csv_rows(root / 'training/odometer_manifest.csv')
    evidence = defaultdict(list)
    geometry = defaultdict(list)
    links = defaultdict(set)
    studio = root / 'Odometer_Annotation_Studio/data/annotations.sqlite3'
    if studio.is_file():
        connection = sqlite3.connect(studio.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            for digest, annotation in connection.execute('SELECT sha, annotation FROM images'):
                item = json.loads(annotation)
                for key in ('vehicle_group', 'dashboard_group'):
                    if item.get(key):
                        links[(key, item[key])].add(digest)
                if item.get('status') == 'completed' and item.get('human_verified') is True:
                    evidence[digest].append({**item, 'source': 'annotation_studio'})
                    if item.get('bbox') or item.get('polygon'):
                        geometry[digest].append({'source': 'annotation_studio', 'bbox': item.get('bbox'),
                                                 'polygon': item.get('polygon'), 'display_type': item.get('display_type')})
        finally:
            connection.close()
    for row in csv_rows(root / 'benchmarks/accuracy_rules_v2/before_after_comparison.csv'):
        if row.get('truth_status') == 'existing_verified_hash_matched' and row.get('expected'):
            evidence[row['sha256']].append({'source': 'accuracy_rules_v2_verified', 'mileage': row['expected']})
    for item in json_data(root / 'training/annotations/detector_annotations.json')['items']:
        if item.get('group_id'):
            links[('detector_group', item['group_id'])].add(item['sha256'])
        if item.get('approved_by_human') is True and item.get('annotation_status') == 'approved':
            geometry[item['sha256']].append({'source': 'detector_review', 'bbox': item.get('bbox_xyxy'),
                                             'display_type': item.get('display_type')})
    for digest, item in json_data(root / 'training/odometer_annotations.json')['annotations'].items():
        if item.get('approved') is True and item.get('status') == 'approved':
            geometry[digest].append({'source': 'approved_legacy_box', 'bbox': item.get('bbox_xyxy'),
                                     'display_type': item.get('meter_type')})
    visual = json_data(root / 'training/annotation_tool/visual_groups.json')['files']
    for item in visual.values():
        links[('perceptual_group', item['group_id'])].add(item['sha256'])
    fixed = json_data(root / 'OdoOCR_Hybrid_Colab/manifests/custom_test_20.json')['images']
    fixed_paths = {item['relative_path'].replace('\\', '/') for item in fixed}
    known = {row['sha256'] for row in csv_rows(root / 'benchmarks/accuracy_rules_v2/before_after_comparison.csv')}
    previously_tested = known | {row['sha256'] for row in manifest if row['original_path'].replace('\\', '/') in fixed_paths}
    groups = group_images({row['sha256'] for row in manifest}, links)
    known_groups = {groups[digest] for digest in previously_tested if digest in groups}
    records = []
    for row in manifest:
        digest = row['sha256']
        relative = row['original_path'].replace('\\', '/')
        if verify_images:
            image = root / 'dataset/train' / relative
            if hashlib.sha256(image.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Source image hash mismatch: {relative}')
        verified = resolve_reading(evidence[digest])
        records.append({
            'image': relative, 'sha256': digest, 'group_id': groups[digest], 'category_hint': row['category'],
            'status': verified['status'], 'expected_reading': verified['reading'], 'raw_digits': verified['digits'],
            'unit': verified['unit'], 'fixed20': relative in fixed_paths,
            'previously_benchmarked_group': groups[digest] in known_groups,
            'verified_evidence': [label['source'] for label in evidence[digest]],
            'approved_geometry': geometry[digest],
        })
    return records


def summarize(records):
    unique = {row['sha256']: row for row in records}
    return {
        'images': len(records), 'unique_hashes': len(unique),
        'reading_status_unique': dict(Counter(row['status'] for row in unique.values())),
        'verified_raw_digits_unique': sum(bool(row['raw_digits']) for row in unique.values()),
        'approved_geometry_unique': sum(bool(row['approved_geometry']) for row in unique.values()),
        'groups': len({row['group_id'] for row in records}),
        'fixed20_images': sum(row['fixed20'] for row in records),
        'previously_benchmarked_groups': len({row['group_id'] for row in records if row['previously_benchmarked_group']}),
        'holdout_note': 'Draft grouping requires human vehicle/session review and a prospectively labeled independent test.'
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify-images', action='store_true')
    args = parser.parse_args()
    start = time.perf_counter()
    records = reconcile(ROOT, args.verify_images)
    summary = summarize(records)
    summary['seconds'] = round(time.perf_counter() - start, 3)
    summary['verified_image_hashes'] = args.verify_images
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'ground_truth_reconciled.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    (args.output / 'ground_truth_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (args.output / 'annotation_review_queue.csv').open('w', newline='', encoding='utf-8') as stream:
        fields = ['image', 'sha256', 'group_id', 'category_hint', 'status', 'expected_reading', 'raw_digits', 'unit',
                  'fixed20', 'previously_benchmarked_group']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(row for row in records if row['status'] != 'verified_numeric' or not row['raw_digits'])
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
