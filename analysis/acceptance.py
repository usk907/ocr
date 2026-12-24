"""Field-specific acceptance shared by OCR serializers and evaluation."""
import math


def odometer_decision(item, *, redo=False, clipped=False):
    """Return an independent decision while preserving dashboard-wide status."""
    if not isinstance(item, dict) or item.get('value') is None:
        return {'state': 'retake', 'reasons': ['odometer_missing']}

    reasons = []
    if clipped or item.get('clipped') or item.get('suspected_clipped') or item.get('suspectedIncomplete') or item.get('suspected_incomplete'):
        reasons.append('incomplete_display')
    if item.get('decimalStatus') == 'ambiguous' or item.get('mechanicalPrecisionUnverified'):
        reasons.append('ambiguous_decimal')
    conflict = item.get('hasUnclippedConflict', item.get('unresolvedConflict', item.get('hasConflict')))
    if conflict:
        reasons.append('conflicting_readings')
    if item.get('identitySupported') is False:
        reasons.append('identity_uncertain')
    if item.get('digitAgreementUnverified'):
        reasons.append('mechanical_digits_unverified')
    try:
        score = float(item.get('confidence'))
    except (TypeError, ValueError):
        score = -1.0
    if not math.isfinite(score) or not 0.90 <= score <= 1.0 or item.get('level') not in (None, 'high'):
        reasons.append('insufficient_confidence')
    if item.get('requiresReview') is not False:
        reasons.append('manual_review_required')
    if redo:
        reasons.append('request_retake_required')
    return {'state': 'review' if reasons else 'accepted', 'reasons': reasons}


def acceptance_fields(item, *, redo=False, clipped=False):
    decision = odometer_decision(item, redo=redo, clipped=clipped)
    return {'odometerAccepted': decision['state'] == 'accepted', 'odometerDecision': decision}
