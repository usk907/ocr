"""Report observed confidence risk and coverage; identify whether calibration data are adequate."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def wilson_upper(errors, size, z=1.96):
    if not size:
        return None
    rate = errors / size
    return (rate + z*z/(2*size) + z*math.sqrt(rate*(1-rate)/size + z*z/(4*size*size))) / (1+z*z/size)


def report(rows):
    result = {}
    for endpoint in sorted({r['endpoint'] for r in rows}):
        verified = [r for r in rows if r['endpoint'] == endpoint and r['truth_status'] == 'verified']
        observed = []
        for row in verified:
            field = (row['response'].get('extractedData') or {}).get('odometer') or {}
            confidence = field.get('confidence')
            if isinstance(confidence, (int,float)) and math.isfinite(confidence) and 0 <= confidence <= 1:
                observed.append((confidence, row['exact'], row['accepted']))
        by_bin = defaultdict(list)
        for score, correct, accepted in observed:
            by_bin[min(9, int(score * 10))].append((score, correct))
        thresholds = []
        for cutoff in (.50, .65, .70, .80, .85, .90, .95, .97, .99):
            selected = [correct for score, correct, _ in observed if score >= cutoff]
            wrong = len(selected) - sum(selected)
            thresholds.append({'minimum_heuristic_score': cutoff, 'candidates': len(selected), 'errors': wrong,
                               'coverage': len(selected)/len(verified) if verified else None,
                               'error_rate': wrong/len(selected) if selected else None,
                               'upper_95_percent_error_bound': wilson_upper(wrong, len(selected))})
        positive = sum(correct for _, correct, _ in observed)
        negative = len(observed) - positive
        result[endpoint] = {'verified_images': len(verified), 'scored_candidates': len(observed),
                            'correct_scored_candidates': positive, 'incorrect_scored_candidates': negative,
                            'empirical_bins': [{'range_start': index/10, 'count': len(items),
                                'mean_score': sum(score for score,_ in items)/len(items),
                                'observed_accuracy': sum(correct for _,correct in items)/len(items)}
                                for index, items in sorted(by_bin.items())],
                            'confidence_threshold_sweep': thresholds,
                            'automatic_accepts': sum(accepted for _,_,accepted in observed),
                            'wrong_automatic_accepts': sum(accepted and not correct for _,correct,accepted in observed),
                            'enough_examples_for_exploratory_fit': positive >= 30 and negative >= 30,
                            'production_calibration_ready': False,
                            'reason': 'Selected failure cohort. Require verified positives, negatives and a disjoint prospective calibration/test set.'}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.predictions.read_text(encoding='utf-8').splitlines()]
    result = report(rows)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({endpoint: {key: value for key, value in data.items() if key not in ('empirical_bins','confidence_threshold_sweep')} for endpoint, data in result.items()}, indent=2))
