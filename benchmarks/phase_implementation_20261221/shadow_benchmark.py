"""Measure detector + local OpenOCR hypotheses separately from accepted OCR."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import time
from decimal import Decimal, InvalidOperation

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import main
from analysis.hybrid_shadow import collect_hybrid_proposals
from analysis.recognition import OpenOCRRecognizer


def number(value):
    try:
        result = Decimal(str(value))
        return result if result.is_finite() else None
    except InvalidOperation:
        return None


def run():
    model = ROOT / 'experiments/specialized_ocr/openocr_rec_model.onnx'
    dictionary = model.parent / 'openocr_dict.txt'
    start = time.perf_counter()
    recognizer = OpenOCRRecognizer(model, dictionary)
    setup_seconds = time.perf_counter() - start
    if main._detector is None:
        raise RuntimeError('No local display detector loaded')
    manifest = json.loads((OUTPUT / 'selection.json').read_text(encoding='utf-8'))
    verified = [row for row in manifest if row['truth_status'] == 'verified']
    rows = []
    with (OUTPUT / 'phase4_shadow.jsonl').open('w', encoding='utf-8', buffering=1) as stream:
        for item in verified:
            data = (ROOT / item['path']).read_bytes()
            if hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Source image hash changed')
            originals = []
            frame = main.decode_and_resize(data, source=originals)
            source = next(iter(originals), frame)
            with contextlib.redirect_stdout(io.StringIO()):
                result = collect_hybrid_proposals(source, main._detector, main.run_ocr,
                                                  main.ocr_engine.recognize_txt, recognizer, budget=5.0)
            expected = number(item['expected'])
            rapid = [(c.get('rapidReading') or {}).get('value') for c in result['candidates']]
            openocr = [reading['numericText'] for c in result['candidates'] for reading in c.get('openocr', [])]
            legacy = item.get('before') or {}
            row = dict(item, rapid_exact=any(number(value) == expected for value in rapid),
                       openocr_exact=any(number(value) == expected for value in openocr), result=result)
            rows.append(row)
            stream.write(json.dumps(row, default=str) + '\n')
            print(item['path'], 'proposals', len(result['candidates']), 'seconds', result['seconds'], flush=True)
    durations = sorted(row['result']['seconds'] for row in rows)
    summary = {'verified_images': len(rows), 'with_detector_proposals': sum(bool(r['result']['candidates']) for r in rows),
               'with_openocr_text': sum(any(c.get('openocr') for c in r['result']['candidates']) for r in rows),
               'rapid_exact_candidate_images': sum(r['rapid_exact'] for r in rows),
               'openocr_exact_candidate_images': sum(r['openocr_exact'] for r in rows),
               'any_exact_candidate_images': sum(r['rapid_exact'] or r['openocr_exact'] for r in rows),
               'mean_seconds': round(statistics.mean(durations), 3),
               'p95_seconds': durations[max(0, (95 * len(durations) + 99) // 100 - 1)],
               'setup_seconds': round(setup_seconds, 3),
               'model_sha256': hashlib.sha256(model.read_bytes()).hexdigest(),
               'dictionary_sha256': hashlib.sha256(dictionary.read_bytes()).hexdigest(),
               'interpretation': 'Oracle presence among tentative candidates. No accepted readings were changed.'}
    (OUTPUT / 'phase4_shadow_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
