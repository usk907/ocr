"""Map the original 157 proposals to this implementation's actual delivery status."""
import csv
from collections import Counter
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

IMPLEMENTED = {
    5: 'Review-aware evaluation and trip aliases', 16: 'Predecode byte, dimension and pixel limits',
    51: 'CTC character confidence and alternatives in shadow adapter',
    53: 'Explicit ONNX shape, dtype, vocabulary and probability checks with local artifact run',
    84: 'Legacy unit provenance is observed or defaulted', 92: 'Independent accepted/review/retake decision for both APIs',
    100: 'Shared decision object and compatibility serializers', 103: 'Bounded HTTP deadline, including upload and worker wait',
    104: 'Shared serialized dashboard worker with bounded capacity', 106: 'Additional recovery remains gated; hybrid hypotheses are shadow-only',
    108: 'Recognition-only CTC batch grouping by input shape', 119: 'Public address validation, no redirects and configurable deployed host allowlist',
    120: 'Environment-driven key enforced on all four routes', 122: 'Service-contract route test repaired and exercised',
    123: 'Pinned missing PyMuPDF, Requests and Pillow dependencies', 145: 'Bill auth, bounded workers and PDF render limits before allocation',
    154: 'Signature-based type detection avoids duplicate raster decode',
    71: 'Public responses identify whether km/mi was observed or defaulted',
    75: 'Explicit unsupported handwriting recognition metadata returned for handwritten requests',
}
PARTIAL = {
    2: 'Read-only SHA-256 reconciliation across annotation stores; no annotation histories merged',
    3: 'Fixed20 used in paired development benchmark; prospective test still needed',
    4: 'Known visual, exact and vehicle/dashboard links grouped; human grouping review needed',
    6: 'Evaluation distinguishes verified negative and unverified states; unreadable labels incomplete',
    12: 'Coverage, measured wrong accepts and observable review/retake metrics; independent intervals pending',
    13: 'Detector/recognizer candidate traces and verified shadow evaluation; full oracle ablation pending',
    14: 'Per-request and shadow timing measured; comprehensive per-pass attribution pending',
    15: 'Frozen hash-checked cohort and shadow model/dictionary hashes; full model manifest pending',
    17: 'Retains native images under configurable 12M-pixel bound; larger native-region decode pending',
    18: 'Longest-side and pixel bounds; unified full-source transforms pending',
    26: 'Explicit raw and end-to-end ONNX formats; trained YOLO26n artifact unavailable',
    27: 'Detector proposals available in legacy and V2 optional shadow mode only',
    28: 'Bounded cardinal detector search in shadow; fast default routing not replaced',
    31: 'Multiple source-coordinate shadow candidates; automatic joint ranking remains experimental',
    33: 'Configurable detector threshold, NMS, class IDs and top-K; trained tuning pending',
    34: 'Asymmetric pad on shadow digit crop; physical completeness validation pending',
    35: 'Contextual display crop and separate rectified digit crop in shadow',
    36: 'Reuses perspective rectification on shadow proposals; corner estimator training pending',
    37: 'Cardinal shadow trials and existing fine-angle paths; broader orientation evaluation pending',
    42: 'Shadow source polygons mapped back from cardinal rotations; other legacy transforms remain',
    44: 'Native detector crop and raw/inverted alternatives available in shadow only',
    47: 'Native color retained for shadow crop', 49: 'Paired RapidOCR/OpenOCR crop shadow benchmark; full three-mode comparison pending',
    52: 'Recognition-only rectified shadow crop adapter; normal recovery still uses existing pipeline',
    58: 'Independent recognizer hypotheses tested on 14 failures without promoting them',
    60: 'Shared decimal/conflict guards and inferred analog review policy; validated specialist pending',
    66: 'Physical digit strings and decimal position exposed on parser/serializer; some older fallback fields lack raw digits',
    72: 'Explicit short readings and leading-zero tests; row-specific training pending',
    73: 'Raw and inverted local shadow crop variants; display-specific polarity experiment pending',
    79: 'Independent odometer decision rejects trip-only and uncertain identity; semantic model improvements pending',
    80: 'Conflict, ambiguous decimal, clipping and inferred analog evidence block new automatic decision; unknown visual omissions still possible',
    82: 'Explicit labeled totals below 10 supported; other distribution priors unchanged',
    93: 'Field decision and V2 review flag added; compatibility dashboard status retained',
    94: 'Conservative evidence gates; full visual completeness validation awaits verified model',
    95: 'Separate OCR confidence, decimal evidence, detector score and final decision; final calibrated probability unavailable',
    97: 'Missing, conflict, incomplete, decimal, identity and review reason codes; blur/orientation reasons pending',
    98: 'Raw digit/decimal metadata and unit provenance; exact decimal internal representation across all branches pending',
    99: 'Shadow source polygons and character evidence; full winner provenance unification pending',
    107: 'V2 sufficiency calculation cached; broader request crop and detector caching pending',
    112: 'Configurable ONNX/OpenCV threads with local candidate benchmark; target-server capacity unverified',
    113: 'Paired HTTP latency and optional peak working-set collection; stage and load profiling pending',
    115: 'Configurable diagnostic output and structured request identifiers/status/timing; richer trace sampling pending',
    116: 'Allocation and queue limits, native-retention cap; intermediate frame scheduling pending',
    121: 'Body/pixel/page and queue/deadline limits; independent rate limiter pending',
    124: 'Environment configuration for bind, auth, detector schema, worker and CPU settings; remaining rules scattered',
    125: 'Checksummed source cohort and OpenOCR artifact/dictionary benchmark; production artifact allowlist pending',
    126: 'Health now reports detect/recognizer load and configuration; deployment readiness probe pending',
    127: 'Request IDs, timing/status and sanitized download logging; aggregates and full model revision logs pending',
    128: 'Sanitized dashboard and bill download errors; complete status taxonomy pending',
    129: 'Local full unit and paired-image regressions; clean CI deployment build pending',
    130: 'Shadow mode and archived pre-phase snapshots, local paired comparison; external canary pending',
    133: 'Route compatibility and deprecated fitz import fixed; HTTP test-client warning remains',
    137: 'Detector schema adapter and local CTC recognizer integrated behind optional shadow; full interface migration pending',
    138: '46 legacy and 2 V2 real image requests paired; independent diverse labels incomplete',
    139: 'Tests for trip-only, medium/review, conflicts, short totals and auth; all client combinations pending',
    140: 'Timeout/overload recovery and HTTP auth/resource tests; production concurrent load pending',
    143: 'Repeated V2 sufficiency calculations cached; broader consolidation pending',
    144: 'Phase report and configuration summary document implementation; full architecture migration pending',
    147: 'Per-page and document render budgets before allocation; quality-adaptive DPI selection pending',
    155: 'Embedded-PDF and oversized-page real fixtures; broader multi-page stitching pending',
    30: 'Removed unsafe early exit on any parsed number; established evidence policy preserved',
    38: 'Expanded center recovery crop from 12-88%/12-85% to 3-97% on both axes',
    51: 'Tested CTC character alternatives. Full low-confidence request routing still pending',
    122: 'Service contract and all local test paths fixed; final suite passed',
}
BLOCKED = {
    1: 'Requires manual verified raw digit readings', 8: 'Requires human-reviewed hard-negative and field geometry labels',
    9: 'Requires additional independent human visual review', 10: 'Requires prospective routine-production sample',
    32: 'Requires verified hard-negative labels and a training split', 50: 'Requires verified digit-string training corpus',
    63: 'Requires verified integer/fractional mechanical classification corpus', 68: 'Requires independently reviewed wheel-level evaluation data',
    69: 'Requires independently observed digit-slot annotations', 70: 'Requires verified wheel-level labels and training',
    74: 'Requires verified missing-segment training samples', 88: 'Requires labeled positive/negative candidate evidence',
    90: 'Requires labeled ranking examples', 96: 'Available verified runtime subset has no correct reads; confidence fitting is unsupported',
    101: 'Requires actual Java consumer contract', 118: 'Requires target hardware and comparable deployment execution',
    152: 'Requires verified invoice corpus', 153: 'Requires verified invoice corpus',
}

rows = []
section = ''
for line in (ROOT / 'OCR_PIPELINE_IMPROVEMENT_BACKLOG.md').read_text(encoding='utf-8').splitlines():
    if line.startswith('## '):
        section = line[3:]
    match = re.match(r'^- \*\*(P[0-3])\*\* (.*)$', line)
    if not match:
        continue
    i = len(rows) + 1
    if i in IMPLEMENTED:
        state, evidence = 'implemented', IMPLEMENTED[i]
    elif i in PARTIAL:
        state, evidence = 'partial', PARTIAL[i]
    elif i in BLOCKED:
        state, evidence = 'blocked', BLOCKED[i]
    else:
        state, evidence = 'pending', 'Further implementation and controlled validation required.'
    rows.append(dict(id=i, section=section, priority=match[1], improvement=match[2], status=state, evidence=evidence))
assert len(rows) == 157
with (HERE / 'backlog_status.csv').open('w', newline='', encoding='utf-8-sig') as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(dict(Counter(r['status'] for r in rows)))
