"""Paired HTTP benchmarks for the phased OCR improvements, using local files only."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time
from decimal import Decimal, InvalidOperation

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selection():
    path = OUTPUT / 'selection.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    saved = json.loads((ROOT / 'benchmarks/accuracy_rules_v2/selection.json').read_text(encoding='utf-8'))
    comparison = list(csv.DictReader((ROOT / 'benchmarks/accuracy_rules_v2/before_after_comparison.csv').open(encoding='utf-8')))
    by_hash = {row['sha256']: row for row in comparison}
    selected = {}
    for item in saved:
        record = by_hash.get(item['sha256'], {})
        verified = record.get('truth_status') == 'existing_verified_hash_matched'
        control = record.get('cohort') == 'correct56' and record.get('numerically_correct') == 'True'
        if verified or control:
            selected[item['sha256']] = {
                'path': item['path'], 'sha256': item['sha256'],
                'expected': record.get('expected'), 'truth_status': 'verified' if verified else 'provisional',
                'cohort': 'verified_failures' if verified else 'regression_controls',
            }
    fixed = json.loads((ROOT / 'OdoOCR_Hybrid_Colab/manifests/custom_test_20.json').read_text(encoding='utf-8'))
    for item in fixed['images']:
        image = ROOT / 'dataset' / 'train' / item['relative_path']
        digest = sha256(image)
        selected.setdefault(digest, {'path': str(image.relative_to(ROOT)), 'sha256': digest,
                                     'expected': None, 'truth_status': 'unverified', 'cohort': 'fixed20'})
    prior_rows = {}
    for prior_path in (OUTPUT / 'phase3.jsonl', OUTPUT / 'phase6_tuned.jsonl'):
        if prior_path.exists():
            prior_rows.update({row['sha256']: row for row in map(json.loads, prior_path.read_text(encoding='utf-8').splitlines())})
    for digest, item in selected.items():
        if digest in prior_rows:
            prior = prior_rows[digest]
            field = (prior.get('response', {}).get('extractedData') or {}).get('odometer') or {}
            item.update(baseline_value=prior.get('value'), baseline_accepted=prior.get('accepted'),
                        baseline_seconds=prior.get('seconds'), baseline_response_status=prior.get('response', {}).get('status'),
                        baseline_redo_required=prior.get('response', {}).get('redoRequired'),
                        baseline_review_required=bool(field.get('requiresReview')))
    rows = list(selected.values())
    path.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    return rows


def numeric(value):
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def summarize(rows):
    summary = {}
    for endpoint in dict.fromkeys(row['endpoint'] for row in rows):
        group = [row for row in rows if row['endpoint'] == endpoint]
        verified = [row for row in group if row['truth_status'] == 'verified']
        times = sorted(row['seconds'] for row in group)
        summary[endpoint] = {
            'images': len(group), 'http_errors': sum(row['http'] != 200 for row in group),
            'verified_images': len(verified), 'verified_exact': sum(row['exact'] for row in verified),
            'verified_wrong_auto': sum(row['accepted'] and not row['exact'] for row in verified),
            'automatic_accepts': sum(row['accepted'] for row in group),
            'blank': sum(row['value'] is None for row in group),
            'review_required': sum(bool((row['response'].get('extractedData') or {}).get('odometer', {}).get('requiresReview')) for row in group),
            'retake_required': sum(bool(row['response'].get('redoRequired')) for row in group),
            'mean_seconds': round(statistics.mean(times), 3),
            'p50_seconds': round(statistics.median(times), 3),
            'p95_seconds': round(times[max(0, (95 * len(times) + 99) // 100 - 1)], 3),
            'p99_seconds': round(times[max(0, (99 * len(times) + 99) // 100 - 1)], 3),
        }
    return summary


def run(source, label, endpoints, paired_with=None, smoke=False):
    sys.path.insert(0, str(source.resolve()))
    os.environ['OCR_DISPLAY_MODEL'] = str(ROOT / 'runs/odo_detector/weights/best.onnx')
    for flag in ('OCR_VISUAL_SHADOW', 'OCR_VISUAL_ADAPTIVE', 'OCR_EXPERIMENTAL_RANKING',
                 'OCR_ADDITIONAL_RECOVERY', 'OCR_ADDITIONAL_RECOVERY_SHADOW'):
        os.environ[flag] = '0'
    import main
    from fastapi.testclient import TestClient
    images = selection()
    if smoke:
        images = ([r for r in images if r['cohort'] == 'verified_failures'][:3]
                  + [r for r in images if r['cohort'] == 'regression_controls'][:3]
                  + [r for r in images if r['cohort'] == 'fixed20'][:2])
    pairs = None
    if paired_with:
        pairs = {(r['endpoint'], r['sha256']) for r in (
            json.loads(line) for line in (OUTPUT / f'{paired_with}.jsonl').read_text(encoding='utf-8').splitlines())}
    rows = []
    with TestClient(main.app) as client, (OUTPUT / f'{label}.jsonl').open('w', encoding='utf-8', buffering=1) as stream:
        for endpoint in endpoints:
            cohort = [item for item in images if pairs is None or (endpoint, item['sha256']) in pairs]
            for index, item in enumerate(cohort, 1):
                path = ROOT / item['path']
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != item['sha256']:
                    raise ValueError(f'Image identity changed: {path}')
                start = time.perf_counter()
                with contextlib.redirect_stdout(io.StringIO()):
                    result = client.post(endpoint, files={'file': (path.name, data)})
                seconds = time.perf_counter() - start
                body = result.json()
                field = (body.get('extractedData') or {}).get('odometer') or {}
                value = field.get('value')
                accepted = body.get('odometerAccepted', bool(value is not None and
                    not body.get('redoRequired') and not field.get('requiresReview') and
                    field.get('level') == 'high'))
                row = dict(item, endpoint=endpoint, http=result.status_code, value=value,
                           response_status=body.get('status'), redo_required=body.get('redoRequired'),
                           review_required=bool(field.get('requiresReview')),
                           accepted=accepted, exact=item['expected'] is not None and numeric(value) == numeric(item['expected']),
                           seconds=seconds, response=body)
                stream.write(json.dumps(row, default=str) + '\n')
                rows.append(row)
                print(f'{label} {endpoint} {index}/{len(cohort)} {path.name} {seconds:.2f}s', flush=True)
    summary = summarize(rows)
    try:
        import psutil
        memory = psutil.Process().memory_info()
        summary['process_working_set_mib'] = round(memory.rss / 2**20, 2)
        if hasattr(memory, 'peak_wset'):
            summary['process_peak_working_set_mib'] = round(memory.peak_wset / 2**20, 2)
    except ImportError:
        pass
    (OUTPUT / f'{label}_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


def compare(before, after, subset=False):
    def load(label):
        return {(r['endpoint'], r['sha256']): r for r in (
            json.loads(line) for line in (OUTPUT / f'{label}.jsonl').read_text(encoding='utf-8').splitlines())}
    old, new = load(before), load(after)
    if (not subset and old.keys() != new.keys()) or not new.keys() <= old.keys():
        raise ValueError('Benchmark cohorts do not match')
    old = {key: old[key] for key in new}
    report = {}

    def requires_review(row):
        extracted = row['response'].get('extractedData') or {}
        item = extracted.get('odometer') or {}
        return bool(item.get('requiresReview'))

    for endpoint in dict.fromkeys(key[0] for key in old):
        pairs = [(old[key], new[key]) for key in old if key[0] == endpoint]
        report[endpoint] = {
            'pairs': len(pairs),
            'changed_values': [a['path'] for a, b in pairs if a['value'] != b['value']],
            'lost_verified_exact': [a['path'] for a, b in pairs if a['truth_status'] == 'verified' and a['exact'] and not b['exact']],
            'new_verified_exact': [a['path'] for a, b in pairs if a['truth_status'] == 'verified' and not a['exact'] and b['exact']],
            'lost_provisional_exact': [a['path'] for a, b in pairs if a['truth_status'] == 'provisional' and a['exact'] and not b['exact']],
            'new_http_errors': [a['path'] for a, b in pairs if a['http'] == 200 and b['http'] != 200],
            'changed_status': [a['path'] for a, b in pairs if a['response'].get('status') != b['response'].get('status')],
            'changed_redo': [a['path'] for a, b in pairs if a['response'].get('redoRequired') != b['response'].get('redoRequired')],
            'changed_review': [a['path'] for a, b in pairs if requires_review(a) != requires_review(b)],
            'changed_acceptance': [a['path'] for a, b in pairs if a['accepted'] != b['accepted']],
            'before_mean_seconds': round(statistics.mean(a['seconds'] for a,b in pairs), 3),
            'after_mean_seconds': round(statistics.mean(b['seconds'] for a,b in pairs), 3),
        }
    (OUTPUT / f'{before}_vs_{after}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--label')
    parser.add_argument('--endpoints', nargs='+', default=['/analyze', '/v2/analyze'])
    parser.add_argument('--compare', nargs=2)
    parser.add_argument('--compare-subset', nargs=2)
    parser.add_argument('--paired-with')
    parser.add_argument('--summarize')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.compare_subset:
        compare(*args.compare_subset, subset=True)
    elif args.summarize:
        rows = [json.loads(line) for line in (OUTPUT / f'{args.summarize}.jsonl').read_text(encoding='utf-8').splitlines()]
        report = summarize(rows)
        (OUTPUT / f'{args.summarize}_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
    else:
        run(args.source, args.label, args.endpoints, args.paired_with, args.smoke)
