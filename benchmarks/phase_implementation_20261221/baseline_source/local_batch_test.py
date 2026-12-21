"""Offline, resumable benchmark. Predictions are never ground truth."""
import argparse
import asyncio
import csv
import hashlib
import importlib.util
import io
import os
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--source', default='.')
    ap.add_argument('--version', choices=['legacy', 'v2'], default='legacy')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--ground-truth', help='CSV with image,odometer,trip; blank means unverified')
    args = ap.parse_args()
    source = Path(args.source).resolve()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tracked = [source / 'main.py', source / 'parsers/odometer.py']
    if args.version == 'v2': tracked += sorted((source / 'analysis').glob('*.py'))
    fingerprint = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}
    if args.version == 'v2':
        model = Path(os.environ.get('OCR_DISPLAY_MODEL', str(source / 'runs/odo_detector/weights/best.onnx')))
        fingerprint['detector_enabled'] = os.environ.get('OCR_DISABLE_DETECTOR') != '1'
        fingerprint['detector_sha256'] = hashlib.sha256(model.read_bytes()).hexdigest() if model.is_file() else None
    metadata = out.with_suffix('.metadata.json')
    if metadata.exists() and json.loads(metadata.read_text()) != fingerprint:
        raise SystemExit('Code changed: use a new benchmark output path')
    metadata.write_text(json.dumps(fingerprint, indent=2))
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location('benchmark_service', source / 'main.py')
    service = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(service)
    # Keep benchmark evidence while exercising the actual public formatter and
    # endpoint once per image. Public API responses remain intentionally small.
    detailed_result = {}
    if args.version == 'v2':
        public_formatter = service.format_response
        def capture_result(result):
            detailed_result.clear()
            detailed_result.update(result)
            return public_formatter(result)
        service.format_response = capture_result
    from starlette.datastructures import UploadFile
    done = set()
    if out.exists():
        done = {json.loads(line)['image'] for line in out.read_text().splitlines()}
    images = sorted((source / 'dataset/raw_images').glob('*.jpg'))[:args.limit]
    with out.open('a', encoding='utf-8') as f:
        for i, path in enumerate(images, 1):
            if path.name in done:
                continue
            data = path.read_bytes()
            record = {'image': path.name, 'sha256': hashlib.sha256(data).hexdigest()}
            try:
                upload = UploadFile(file=io.BytesIO(data), filename=path.name)
                if args.version == 'legacy':
                    result = asyncio.run(service.analyze_image(file=upload, image_url=None, doc_type='odometer'))
                else:
                    result = asyncio.run(service.analyze_v2(file=upload, analysis_type='dashboard'))
                record['result'] = dict(detailed_result) if args.version == 'v2' else result
                if args.version == 'v2':
                    record['publicResponse'] = result
            except Exception as exc:
                record['error'] = str(exc)
            f.write(json.dumps(record) + '\n')
            f.flush()
            print(f'{i}/{len(images)} {path.name}', flush=True)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    with out.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image', 'sha256', 'status', 'odometer', 'trip', 'processing_time_sec', 'error'])
        writer.writeheader()
        for row in rows:
            r = row.get('result', {})
            p = r.get('parameters', r.get('extractedData', {}))
            writer.writerow({'image': row['image'], 'sha256': row['sha256'], 'status': r.get('status'),
                             'odometer': (p.get('odometer') or {}).get('value'),
                             'trip': (p.get('trip') or {}).get('value'),
                             'processing_time_sec': r.get('processingTimeSec'), 'error': row.get('error')})

    if args.ground_truth:
        with open(args.ground_truth, newline='', encoding='utf-8-sig') as f:
            truth = {r['image']: r for r in csv.DictReader(f)}
        metrics = {}
        for field in ('odometer', 'trip'):
            verified = accepted = correct = 0
            for row in rows:
                expected = truth.get(row['image'], {}).get(field, '').strip()
                if not expected: continue
                verified += 1
                r = row.get('result', {})
                p = r.get('parameters', r.get('extractedData', {}))
                value = (p.get(field) or {}).get('value')
                if value is not None:
                    accepted += 1
                    correct += float(value) == float(expected)
            metrics[field] = dict(verified=verified, accepted=accepted, correct=correct,
                exactMatch=correct/verified if verified else None,
                acceptedPrecision=correct/accepted if accepted else None)
        out.with_suffix('.metrics.json').write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
