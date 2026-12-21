# Twenty-minute phased OCR implementation

The original 157-proposal backlog is tracked individually in [backlog_status.csv](backlog_status.csv). Implementation concentrated on P0 service and acceptance correctness, then on annotation reconciliation, source-image handling, recognition adapters, shadow evaluation and runtime controls. No production deployment or external upload was performed. Model weights and original annotations were preserved. This is an incremental delivery with measurable remaining work.

Ledger status: 17 implemented, 60 partially addressed, 18 blocked by missing labels, artifacts, hardware or integration evidence, and 62 pending. Final local suite passed **202 of 202 tests**. The [direct baseline-to-phase-3 comparison](baseline_vs_phase3.json) confirms unchanged numeric values, dashboard status and redo outcomes for all 48 paired requests. Only the two intended V2 automatic acceptance decisions changed.

## Phase 1 — API and service safety

- Shared `odometerAccepted` and `odometerDecision` fields distinguish an automatically usable total from a reviewable candidate or a missing odometer. Existing dashboard-wide status semantics and numeric values are retained.
- Environment-configurable authentication now covers both dashboard and both bill routes. Non-loopback deployment requires a key and explicit allowed dashboard-image hosts. URL redirects are disabled, resolved addresses must be public, and download errors omit exception details.
- Dashboard and bill workers have bounded capacity and HTTP deadlines. Shared dashboard inference is serialized. A timed-out native inference keeps its worker slot until it finishes.
- Compressed body, decoded pixels, source dimensions, PDF page rendering and document memory limits are checked. Runtime dependencies include the installed Pillow, PyMuPDF and Requests versions.
- Evaluation now distinguishes numerical correctness, automatic acceptance, manual review, negative rejection and redo, and normalizes trip aliases.

Paired gate across 46 legacy and two V2 HTTP requests recorded zero numeric changes, zero new HTTP errors, and zero loss of exact provisional controls. [Phase 1 comparison](baseline_vs_phase1.json). V2 still automatically accepted both known wrong difficult cases at this stage.

## Phase 2 — Ground truth and groups

The read-only reconciler verified 878 image hashes (877 unique images), associated 14 pre-existing verified numeric labels and 43 unique approved geometries. It found 863 unique images without verified numeric ground truth and zero verified raw digit strings. It preserves the known fixed20 and perceptually correlated groups, and marks previously benchmarked groups. Group assignments require review for vehicle/session correlation. No provisional OCR transcription was promoted to a verified annotation.

[Reconciliation metrics](phase2_data/ground_truth_summary.json) · [Annotation review queue](phase2_data/annotation_review_queue.csv)

## Phase 3 — Crop handling, decision controls and numerical provenance

- Source image retention is configurable, and very tall images have bounded working dimensions. Source header allocation is enforced before OpenCV decode.
- Explicit short ODO/TRIP values and genuine leading zeroes are preserved. Public digit strings expose decimal position, and legacy unit output identifies defaulted versus observed units.
- The display detector accepts explicitly configured raw multiclass and end-to-end box formats. It supports configurable thresholds, class IDs, input size, NMS and top-K. The available model remains the local YOLO11-format ONNX artifact.
- Inferred analog V2 readings without independent digit evidence remain reviewable even if heuristic scores are high. The old `SUCCESS` dashboard response remains available, while `requiresReview` and `odometerAccepted` control the automatic-use decision. Repeated sufficiency checks reuse results within a request.

The paired 48-request gate again preserved every numeric output and had zero new HTTP errors, with zero losses among verified or provisional exact controls. Both known incorrect V2 automatic accepts became reviewable, from 2/2 to 0/2. Exact-match numerical accuracy on the verified difficult subset remained unchanged at zero. [Phase 3 comparison](phase1_vs_phase3.json)

## Phase 4 — Local recognition experiment

The optional hybrid adapter evaluates native detector candidates at cardinal orientations, maps region and digit polygons to source coordinates, reads rectified raw/inverted crops, and exposes OpenOCR CTC character probabilities and alternatives. It validates model/dictionary compatibility and groups similarly shaped crops in bounded batches. Every hybrid candidate requires review. The current pipeline's selected reading and acceptance remain authoritative.

The shadow benchmark used 14 verified failure images and the existing local detector and OpenOCR artifacts. Eight images had detector proposals, five had OpenOCR text, and one contained an exact numeric OpenOCR candidate (RapidOCR crop candidates contained zero exact readings). Mean shadow runtime was 1.679 s and P95 3.988 s with the stated local CPU settings. This is oracle candidate presence from a failure cohort. The new candidate was not automatically promoted. [Phase 4 results](phase4_shadow_summary.json)

## Phase 5 — Confidence evidence

The confidence report provides observed accuracy by confidence bin, threshold coverage and Wilson upper error bounds. The verified failure cohort contains zero correct scored candidates in either route, so a defensible fit cannot be made from current labels. The existing scores remain heuristic and no fitted calibration model is activated. [Confidence report](phase5_confidence.json)

## Phase 6 — Runtime and observability

- Added opt-in ONNX and OpenCV thread settings, configurable diagnostic logging, structured HTTP request identifiers/status/timing, and model/configuration health details.
- The worker capacity test confirms a timed-out native operation blocks additional work until completion. Bill tests cover real embedded PDF text and rejection of a huge PDF before rendering.
- CPU settings are explicitly configurable and remain at installed defaults unless deployment benchmarks justify changes. A paired tuning experiment is recorded separately from the default recognition baseline.

The final configured two-thread ONNX/OpenCV experiment completed all 48 paired requests with no numeric, status, redo, or acceptance changes and zero new HTTP errors. Its observed means were slower than the phase-3 default run (legacy 3.846 s versus 2.300 s, V2 13.711 s versus 8.075 s). Local peak process working set was 928.64 MiB. CPU tuning remains opt-in, and the timing observations are from sequential desktop runs subject to machine load. [Phase 6 summary](phase6_tuned_summary.json) · [Phase 6 paired comparison](phase3_vs_phase6_tuned.json)

## Phase 7 — Deployment preparation

The source snapshots in `baseline_source`, `phase1_source`, and `phase3_source` preserve the actual modules used for the paired benchmark. The root remains the working implementation. The application still defaults to local loopback.

| Environment variable | Purpose |
|---|---|
| `OCR_HOST`, `OCR_PORT`, `OCR_API_KEY` | Bind address, port and authentication key |
| `OCR_ALLOWED_IMAGE_HOSTS` | Comma-separated exact permitted remote image hosts |
| `OCR_REQUEST_TIMEOUT_SEC` | Dashboard deadline, default 60 seconds |
| `OCR_BILL_REQUEST_TIMEOUT_SEC` | Bill deadline, default 120 seconds |
| `OCR_MAX_PENDING`, `OCR_FETCH_MAX_PENDING` | Dashboard and download concurrency limits |
| `OCR_MAX_IMAGE_PIXELS`, `OCR_MAX_IMAGE_SIDE`, `OCR_NATIVE_SOURCE_MAX_PIXELS` | Image allocation bounds |
| `OCR_DISPLAY_MODEL`, `OCR_DISPLAY_OUTPUT_FORMAT`, `OCR_DISPLAY_CLASS_IDS` | Explicit detector artifact and output schema |
| `OCR_DISPLAY_THRESHOLD`, `OCR_DISPLAY_NMS`, `OCR_DISPLAY_INPUT_SIZE`, `OCR_DISPLAY_TOP_K` | Detector settings |
| `OCR_HYBRID_SHADOW=1` | Experimental review-only proposals through both API paths |
| `OCR_OPENOCR_MODEL`, `OCR_OPENOCR_DICTIONARY` | Explicit local OpenOCR artifacts when shadow is requested |
| `OCR_ORT_INTRA_THREADS`, `OCR_ORT_INTER_THREADS`, `OCR_OPENCV_THREADS` | Optional CPU thread tuning |
| `OCR_DIAGNOSTICS=0` | Disable verbose raw OCR diagnostics; retained by default for loopback development |

Before an external release, the consumer must specifically validate `odometerAccepted`, handle review outcomes and verify the existing Java contract. The shadow branch stays disabled by default. Target-server concurrency, memory and prospective accuracy have not been established by local tests.

## Outstanding work

See the complete [157-item implementation ledger](backlog_status.csv). The largest remaining dependency is human verified raw reading, wheel, display, and field labels, followed by a vehicle-disjoint prospective test set and actual trained YOLO26n/OpenOCR artifacts. These are required for model fine-tuning, independent recognition verification, full digit-count and wheel calibration, and automatic acceptance expansion. The local benchmark tested only two V2 failure images, so its reduction in false accepts is specific to those inputs. It does not provide a deployment-wide estimate.
