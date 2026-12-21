"""Exact decimal comparison against independently verified image annotations."""
import argparse
import csv
import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
import statistics


def number(value):
    if value is None or str(value).strip() == '': return None
    try:
        result = Decimal(str(value).replace(',', ''))
        return result if result.is_finite() else None
    except InvalidOperation: return None


def metrics(rows):
    verified = [r for r in rows if r['verified'] and r['has_odometer_truth']]
    accepted = [r for r in rows if r['verified'] and r['outcome'] in ('correct', 'incorrect_accepted')]
    correct = sum(r['outcome'] == 'correct' for r in verified)
    wrong = sum(r['outcome'] == 'incorrect_accepted' for r in accepted)
    evaluable = [r for r in rows if r['verified'] and (r['has_odometer_truth'] or r['complete_annotation'])]
    def ratio(n, d): return n / d if d else None
    times = sorted(r['processing_time_sec'] for r in rows if r['processing_time_sec'] is not None)
    classified = [r for r in rows if r['parameter_match'] is not None]
    return {'images': len(rows), 'verified_odometer_images': len(verified),
            'exact_match_odometer_accuracy': ratio(correct, len(verified)),
            'accepted_reading_precision': ratio(correct, len(accepted)),
            'incorrect_acceptance_rate': ratio(wrong, len(evaluable)),
            'accepted_verified_images': len(accepted),
            'redo_rate': ratio(sum(r['status'].upper() == 'REDO' for r in rows), len(rows)),
            'odometer_trip_parameter_exact_match': ratio(sum(r['parameter_match'] for r in classified), len(classified)),
            'parameter_evaluated_images': len(classified),
            'average_processing_sec': statistics.mean(times) if times else None,
            'p95_processing_sec': times[max(0, __import__('math').ceil(.95 * len(times)) - 1)] if times else None,
            'outcomes': dict(Counter(r['outcome'] for r in rows))}


def evaluate(predictions, annotations):
    truth = {r['image']: r for r in annotations}
    rows = []
    for pred in predictions:
        t = truth.get(pred['image'], {})
        if t.get('sha256') and t['sha256'] != pred['sha256']:
            raise ValueError('Annotation/image hash mismatch: ' + pred['image'])
        r = pred.get('result', {})
        params = r.get('parameters', r.get('extractedData', {}))
        status = r.get('status', 'ERROR')
        value = (params.get('odometer') or {}).get('value')
        verified = t.get('verification_status') == 'verified' and bool(t.get('reviewer'))
        expected = number(t.get('odometer'))
        outcome = 'error' if 'error' in pred else 'unverified'
        if verified and expected is not None and 'error' not in pred:
            outcome = 'redo' if value is None or status.upper() == 'REDO' else ('correct' if number(value) == expected else 'incorrect_accepted')
        elif verified and t.get('readable') == 'yes' and value is not None and status.upper() != 'REDO':
            outcome = 'incorrect_accepted'
        keys = ['odometer', 'trip', 'trip_a', 'trip_b']
        # Complete parameter annotation is explicitly flagged by readable=yes;
        # empty fields then mean visually absent, not unknown.
        match = None
        if verified and t.get('readable') == 'yes':
            match = all(number((params.get(k) or {}).get('value')) == number(t.get(k)) for k in keys)
        rows.append({'image': pred['image'], 'split': t.get('split', ''), 'status': status,
                     'odometer': value, 'expected_odometer': t.get('odometer', ''),
                     'outcome': outcome, 'verified': verified, 'has_odometer_truth': expected is not None,
                     'complete_annotation': t.get('readable') == 'yes',
                     'parameters_json': json.dumps(params),
                     'parameter_match': match, 'dashboard_type': t.get('dashboard_type', ''),
                     'lighting': t.get('lighting', ''), 'failure_category': t.get('failure_category', ''),
                     'processing_time_sec': r.get('processingTimeSec'),
                     'reason': ';'.join(r.get('reasons', [])) or pred.get('error', '')})
    summary = {'overall': metrics(rows), 'subsets': {},
               'failure_categories': dict(Counter(r['failure_category'] or 'unannotated' for r in rows if r['outcome'] != 'correct'))}
    for key in ('split', 'dashboard_type', 'lighting'):
        summary['subsets'][key] = {v: metrics([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('predictions'); ap.add_argument('--annotations', default='benchmarks/annotation_manifest.csv')
    ap.add_argument('--output', required=True); args = ap.parse_args()
    predictions = [json.loads(x) for x in Path(args.predictions).read_text().splitlines()]
    annotations = list(csv.DictReader(Path(args.annotations).open(encoding='utf-8-sig')))
    rows, summary = evaluate(predictions, annotations)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.json').write_text(json.dumps(summary, indent=2))
    with out.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(summary['overall'], indent=2))


if __name__ == '__main__': main()
