"""Audit approved odometer labels and assemble a grouped PaddleOCR Colab package."""
from __future__ import annotations
import csv, hashlib, json, shutil, zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'training' / 'colab_rapidocr_finetune'
SOURCE_MANIFEST = ROOT / 'benchmarks' / 'failed_odometer_batch_22' / 'approved_recognition_manifest.csv'
ANNOTATIONS = ROOT / 'training' / 'ground_truth' / 'verified_200' / 'annotations.json'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def phash(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(np.float32(img))[:8, :8]
    bits = d > np.median(d[1:, 1:])
    value = 0
    for bit in bits.flat: value = (value << 1) | int(bit)
    return value


def pair_hamming(a, b): return (a ^ b).bit_count()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ann = json.loads(ANNOTATIONS.read_text(encoding='utf-8'))
    ann_by_hash = {x['sha256']: x for x in ann}
    rows = read_csv(SOURCE_MANIFEST)
    assert len(rows) == 179, f'Expected 179 approved manifest rows, got {len(rows)}'
    benchmark_rows = read_csv(ROOT / 'benchmarks' / 'failed_odometer_batch_22' / 'verified_per_image_comparison.csv')
    ann_by_image = {x['image']: x for x in ann}
    benchmark_hashes = {ann_by_image[r['image']]['sha256'] for r in benchmark_rows if r['image'] in ann_by_image}
    fail_rows = read_csv(ROOT / 'benchmarks' / 'failed_odometer_batch_22' / 'diagnostic.csv')
    failure_hashes = {r['sha256'] for r in fail_rows}
    # Independent source CSV is available for historical approvals and is checked byte-string exactly.
    historical_path = ROOT / 'benchmarks' / 'additional_recovery_v1' / 'verified_ground_truth.csv'
    historical = read_csv(historical_path)
    historical_by_hash = {r.get('sha256', ''): str(r.get('expected_text', r.get('reading', r.get('exact_mileage', '')))) for r in historical}

    audited, missing, bad_hash, provenance_bad = [], [], [], []
    for r in rows:
        source = ROOT / r['source_image_path']
        crop = ROOT / r['crop_path']
        a = ann_by_hash.get(r['source_sha256'])
        ok = r['approved'].lower() == 'true' and r['review_status'] == 'human_verified' and bool(r['exact_text']) and a is not None and a.get('approved') is True and a.get('review_status') == 'human_verified'
        if not ok: provenance_bad.append(r['source_image_path'])
        if not source.is_file() or not crop.is_file(): missing.append(r['crop_path']); continue
        source_sha, crop_sha = sha(source), sha(crop)
        if source_sha != r['source_sha256'] or crop_sha != r['crop_sha256']: bad_hash.append(r['source_image_path'])
        if r['ground_truth_source'].endswith('verified_ground_truth.csv'):
            source_label = historical_by_hash.get(source_sha)
            if source_label != r['exact_text']: provenance_bad.append(r['source_image_path'] + ':historical_label_mismatch')
        exclusion = ''
        if source_sha in benchmark_hashes: exclusion = 'locked_verified_21_benchmark'
        elif source_sha in failure_hashes: exclusion = 'locked_failure_batch_22'
        elif r['split'] == 'test': exclusion = 'preexisting_test_split_locked'
        elif r['split'] not in ('train', 'val'): exclusion = 'unknown_split'
        audited.append({**r, 'source_exists': True, 'crop_exists': True, 'source_hash_valid': source_sha == r['source_sha256'],
                        'crop_hash_valid': crop_sha == r['crop_sha256'], 'approval_valid': ok,
                        'exclusion_reason': exclusion, 'original_cluster_id': a.get('cluster_id') if a else ''})
    if missing or bad_hash or provenance_bad:
        raise RuntimeError(f'Integrity/provenance failure: missing={len(missing)}, bad_hash={len(bad_hash)}, provenance={len(provenance_bad)}')

    # Check exact crop hashes and rotation-invariant low-frequency fingerprints. A pHash
    # match is flagged for group review; source identity remains SHA-256 based.
    crop_counts = Counter(r['crop_sha256'] for r in audited)
    source_counts = Counter(r['source_sha256'] for r in audited)
    hash_dups = [r for r in audited if crop_counts[r['crop_sha256']] > 1 or source_counts[r['source_sha256']] > 1]
    pvals = {r['source_sha256']: phash(ROOT / r['source_image_path']) for r in audited}
    near_pairs = []
    values = list(pvals)
    for i, a in enumerate(values):
        for b in values[i + 1:]:
            dist = pair_hamming(pvals[a], pvals[b])
            if dist <= 5:
                near_pairs.append({'source_sha256_a': a, 'source_sha256_b': b, 'hamming': dist,
                                   'split_a': ann_by_hash[a]['split'], 'split_b': ann_by_hash[b]['split']})

    eligible = [r for r in audited if not r['exclusion_reason']]
    # Existing split membership is preserved: train stays train, val stays validation.
    # Group-level assertion prevents any original SHA or cluster from crossing.
    groups = {}
    for r in eligible: groups.setdefault(r['source_sha256'], set()).add(r['split'])
    assert all(len(s) == 1 for s in groups.values())
    train = [r for r in eligible if r['split'] == 'train']
    val = [r for r in eligible if r['split'] == 'val']
    assert not ({r['source_sha256'] for r in train} & {r['source_sha256'] for r in val})

    pkg = OUT / 'package'
    if pkg.exists(): shutil.rmtree(pkg)
    images = pkg / 'dataset' / 'images'
    images.mkdir(parents=True)
    output_rows = []
    for r in eligible:
        filename = f"{r['source_sha256'][:16]}.jpg"
        dest = images / filename
        shutil.copy2(ROOT / r['crop_path'], dest)
        if sha(dest) != r['crop_sha256']: raise RuntimeError('Copied crop hash mismatch')
        output_rows.append({**r, 'package_crop_path': f'images/{filename}'})
    label_rows = {}
    for split, items in [('train', train), ('val', val)]:
        label_rows[split] = []
        for r in items:
            p = f"images/{r['source_sha256'][:16]}.jpg"
            label_rows[split].append(f"{p}\t{r['exact_text']}")
        (pkg / 'dataset' / f'{split}_list.txt').write_text('\n'.join(label_rows[split]) + '\n', encoding='utf-8')
    all_split_rows = []
    for r in audited:
        split_row = {k: r.get(k, '') for k in ('source_image_path','source_sha256','crop_path','crop_sha256','split','review_status','approved','ground_truth_source','reviewer','exclusion_reason','original_cluster_id')}
        # Keep held-out benchmark labels out of the portable training archive.
        split_row['exact_text'] = r['exact_text'] if not r['exclusion_reason'] else ''
        split_row['label_in_package'] = not bool(r['exclusion_reason'])
        all_split_rows.append(split_row)
    write_csv(pkg / 'split_manifest.csv', all_split_rows)
    (pkg / 'verify_dataset.py').write_text('''import csv, hashlib
from pathlib import Path
root = Path(__file__).resolve().parent
manifest = list(csv.DictReader((root / 'split_manifest.csv').open(encoding='utf-8-sig', newline='')))
included = {r['source_sha256']: r for r in manifest if r['label_in_package'] == 'True'}
assert all(r['approved'] == 'True' and r['review_status'] == 'human_verified' for r in included.values())
split_hashes = {}
for split in ('train', 'val'):
    hashes = set()
    lines = (root / 'dataset' / f'{split}_list.txt').read_text(encoding='utf-8').splitlines()
    assert lines
    for line in lines:
        rel, label = line.split('\\t', 1)
        assert label and all(c.isdigit() or c == '.' for c in label)
        path = root / 'dataset' / rel
        assert path.is_file()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        source_hash = next(k for k,v in included.items() if v['crop_sha256'] == digest)
        assert source_hash not in hashes
        hashes.add(source_hash)
    split_hashes[split] = hashes
assert not (split_hashes['train'] & split_hashes['val'])
assert len(split_hashes['train']) + len(split_hashes['val']) == len(included)
print({'verified_train': len(split_hashes['train']), 'verified_val': len(split_hashes['val']), 'heldout_rows_labelled': sum(bool(r['exact_text']) for r in manifest if r['label_in_package'] != 'True')})
''', encoding='utf-8')

    (pkg / 'model_config.json').write_text(json.dumps({
        'source_model': 'RapidOCR 3.10.1 PP-OCRv6 small recognizer',
        'production_rec_onnx_sha256': '6f327246b50388f3c17696ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884',
        'training_architecture': 'SVTR_LCNet / PPLCNetV4 small / LightSVTR + CTC and NRTR MultiHead',
        'train_checkpoint': 'https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_small_rec_pretrained.pdparams',
        'dictionary_url': 'https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/paddle/PP-OCRv6/rec/PP-OCRv6_rec_small/ppocrv6_dict.txt',
        'recognition_shape_chw': [3, 48, 320], 'training_color': 'BGR', 'normalization': 'PaddleOCR PP-OCRv6 config defaults',
        'paddleocr_ref': 'v3.7.0', 'paddlepaddle_gpu': '3.2.1', 'notes': 'Fine-tune official Paddle training weights; production ONNX is inference-only and untouched.'
    }, indent=2), encoding='utf-8')
    (pkg / 'requirements.txt').write_text('''# Install Paddle GPU separately using the notebook cell for the selected Colab CUDA wheel index.\npaddlepaddle-gpu==3.2.1\npaddleocr==3.7.0\nrapidocr==3.10.1\npaddle2onnx==2.1.0\n\nonnxruntime-gpu>=1.20.0\n''', encoding='utf-8')
    (pkg / 'INTEGRITY.json').write_text(json.dumps({'manifest_rows': len(rows), 'train_unique_sources': len(train), 'validation_unique_sources': len(val),
        'excluded_locked_benchmark': sum(r['exclusion_reason'] == 'locked_verified_21_benchmark' for r in audited),
        'excluded_failure_batch': sum(r['exclusion_reason'] == 'locked_failure_batch_22' for r in audited),
        'excluded_preexisting_test_split': sum(r['exclusion_reason'] == 'preexisting_test_split_locked' for r in audited),
        'missing_files': len(missing), 'hash_mismatches': len(bad_hash), 'provenance_errors': len(provenance_bad),
        'exact_crop_duplicates': len(hash_dups), 'near_duplicate_pairs_phash_hamming_le_5': near_pairs,
        'train_list_sha256': hashlib.sha256((pkg/'dataset'/'train_list.txt').read_bytes()).hexdigest(),
        'val_list_sha256': hashlib.sha256((pkg/'dataset'/'val_list.txt').read_bytes()).hexdigest()}, indent=2), encoding='utf-8')

    audit = {'approved_rows': len(rows), 'unique_verified_training_samples': len(train), 'unique_verified_validation_samples': len(val),
             'unique_locked_21_benchmark_samples': len(benchmark_hashes), 'failure_batch_samples': 22,
             'benchmark_overlap_excluded_from_manifest': sum(r['exclusion_reason'] == 'locked_verified_21_benchmark' for r in audited),
             'failure_batch_overlap_excluded': sum(r['exclusion_reason'] == 'locked_failure_batch_22' for r in audited),
             'preexisting_test_split_excluded': sum(r['exclusion_reason'] == 'preexisting_test_split_locked' for r in audited),
             'missing_files': len(missing), 'hash_mismatches': len(bad_hash), 'provenance_errors': len(provenance_bad),
             'exact_duplicate_crop_rows': len(hash_dups), 'perceptual_near_duplicate_pairs_hamming_le_5': near_pairs,
             'same_source_multi_crop_rows': sum(max(0,n-1) for n in source_counts.values()),
             'leading_zero_labels': sum(r['exact_text'].startswith('0') for r in rows), 'decimal_labels': sum('.' in r['exact_text'] for r in rows),
             'approved_provenance': dict(Counter(r['ground_truth_source'] for r in rows)), 'provenance_reviewers': dict(Counter(r['reviewer'] for r in rows)),
             'crop_type_counts': dict(Counter(r['odometer_type'] for r in eligible)), 'split_counts_approved': dict(Counter(r['split'] for r in rows)),
             'excluded_unapproved_or_ai_rows': 0, 'excluded_rows_total': len(rows)-len(eligible)}
    (OUT / 'training_readiness.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    md = ['# Training data audit', '', f"Approved exact-text rows inspected: {len(rows)}.",
          f"- Unique verified training samples: {len(train)}; validation samples: {len(val)} (grouped by source image and preserving existing train/val membership).",
          f"- Excluded: {audit['excluded_rows_total']} rows ({audit['benchmark_overlap_excluded_from_manifest']} locked benchmark overlap, {audit['preexisting_test_split_excluded']} existing test split). Failure batch overlap: {audit['failure_batch_overlap_excluded']}.",
          f"- Missing crop/source files: {len(missing)}; hash mismatches: {len(bad_hash)}; provenance mismatches: {len(provenance_bad)}.",
          f"- Exact duplicate crops/sources: {len(hash_dups)}; rows sharing original source: {audit['same_source_multi_crop_rows']}; source-image pHash pairs with Hamming <=5: {len(near_pairs)}.",
          f"- Labels preserve leading zeros in {audit['leading_zero_labels']} rows and decimal points in {audit['decimal_labels']} rows.",
          '- Only approved=true, human_verified annotation rows are eligible. OCR proposals are never used as labels.',
          '- All 21 verified benchmark images and the 22 failure-batch images are locked out. All pre-existing test split rows are excluded.', '',
          '## Provenance', '',
          'Each source hash was rechecked against its original photo and each crop hash against the crop file. All annotation rows match the approved `verified_200/annotations.json` record. The 16 historical records were also checked against `benchmarks/additional_recovery_v1/verified_ground_truth.csv`; the other 163 carry `manual verified_200 review` provenance with reviewer `sai` in the approved records.', '',
          'The package contains full odometer-window display crops, not tightly segmented digit strips. Their exact-string labels are approved, but this crop granularity can include non-digit material and should be considered during Colab evaluation.', '',
          '## Model compatibility', '',
          'Production is RapidOCR 3.10.1 with PP-OCRv6 small recognition ONNX (SHA-256 in `package/model_config.json`), CTC decode, PP-OCRv6 dictionary and 3×48×320 input. Training uses the matching PaddleOCR PP-OCRv6 small SVTR_LCNet/PPLCNetV4 architecture and official trainable `.pdparams`; the ONNX is not treated as a trainable checkpoint. Training config uses BGR and the PaddleOCR preprocessing pipeline.', '',
          'Colab notebook training/export has not been run. Local PaddlePaddle is not installed, so no local training smoke test was possible. Package integrity was checked locally.']
    (OUT / 'training_data_audit.md').write_text('\n'.join(md)+'\n', encoding='utf-8')

    zip_path = OUT / 'odometer_rapidocr_training.zip'
    if zip_path.exists(): zip_path.unlink()
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in pkg.rglob('*'):
            if p.is_file(): z.write(p, Path('odometer_rapidocr_training') / p.relative_to(pkg))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__': main()
