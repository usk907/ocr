# OCR pipeline improvement backlog

Review date 21 December 2026. Scope covers the active dashboard OCR APIs, recognition and recovery modules, the hybrid YOLO/OpenOCR experiment, training and evaluation, and the bill OCR routes exposed by the same service.

## Current state and evidence

The legacy `/analyze` route runs RapidOCR and the image-aware `read_dashboard` selection pipeline. `/v2/analyze` runs `DashboardAnalyzer` with its own grouping and confirmation policy and an optional YOLO11-format ONNX display detector. The existing hybrid experiment provides controlled RapidOCR, YOLO + RapidOCR, and YOLO + OpenOCR comparisons. The legacy and V2 policies should be evaluated independently until their differences are reconciled.

| Evidence | Result | Relevance |
|---|---|---|
| Legacy customer-complaint audit | 4/43 exact verified readings, 23 wrong high-confidence returns without review | Prioritize wrong auto-acceptance and field identity. This was a selected failure cohort. |
| Accuracy rules V2 audit, verified subset | 0/14 exact, 6/14 blank, zero automatic accepts | Later review restrictions reduce automatic acceptance on hard failures. Verified reading recovery remains important. |
| Accuracy rules V2 audit, provisional subset | 14/54 numerical matches | Provisional references require confirmation before accuracy claims. |
| Additional recovery experiment | 0/22 exact in disabled, shadow and enabled modes. Mean latency increased from 1.937 s to 4.861 s when enabled. | Investigate recovery yield before adding more search passes. |
| Latest local accuracy benchmark | Mean 1.680 s and P95 2.332 s for its baseline. Candidate mean 1.737 s and P95 2.579 s. | Historical sequential Windows measurements. Benchmark again on target hardware. |
| Local training manifest | 878 images with provisional category metadata (342 mechanical, 325 digital, 211 uncertain) and 878 unlabeled expected readings | Train and calibrate using verified labels. |
| Existing detector annotation JSON | 42 approved, 102 suggestions pending review, 47 unannotated, 1 skipped of 192 records | Complete review and reconcile with the other annotation stores. |
| Current local unit test run | 186 tests, 185 completed successfully, one error in `test_config_routes_and_dependencies` | Correct the test's assumption that every FastAPI route object has `.path`. |

Concrete examples from the remaining-failures CSV include `39009.4` read as `390094` and `15121.4` read as `161214`. These require separate decimal-scale and character-recognition improvements. The historical accuracy statistics describe their named cohorts. Independent routine-production accuracy, current server latency, Java-client behavior, and the performance of a newly trained model remain unmeasured in this review.

Evidence files: [legacy failure report](benchmarks/faulty_odo_analysis/summary.md), [verified and provisional metrics](benchmarks/accuracy_rules_v2/metrics.json), [remaining failures](benchmarks/accuracy_rules_v2/remaining_failures.csv), [accuracy benchmark summary](benchmarks/accuracy_rules_v2/summary.md), [additional recovery experiment](benchmarks/additional_recovery_v1/summary.md), [training manifest](training/odometer_manifest.csv), [existing implementation audit](OCR_IMPLEMENTATION_AUDIT/15_FINAL_AUDIT_SUMMARY.md).

## Priority guide

**P0** covers incorrect automatic decisions, service correctness, release blockers and the evaluation foundation. **P1** covers high-value accuracy and production reliability work. **P2** covers optimization, coverage and controlled alternatives. **P3** covers advanced experiments that need evidence of incremental value.

## 1. Ground truth and measurement

Sources: `training/odometer_manifest.csv`, `training/annotations/detector_annotations.json`, `Odometer_Annotation_Studio/README.md`, `benchmarks/evaluate.py`, `OdoOCR_Hybrid_Colab/README.md`.

- **P0** Complete manually verified raw digit strings and true mileage on the 878-image dataset, preserving leading zeroes and decimal scale.
- **P0** Reconcile the three annotation workflows with one authoritative image SHA-256 mapping, provenance, revision history and review status. Preserve verified existing work.
- **P0** Use the fixed 20-image experiment manifest for reproducible development comparisons. Reserve a prospectively collected, vehicle-disjoint test cohort for release decisions.
- **P0** Group exact duplicates, near duplicates, photo sessions, vehicles and dashboard families before splitting. Keep every related group within one partition.
- **P0** Correct evaluation acceptance logic in `benchmarks/evaluate.py:41–64`. Count automatic acceptance only when the client-facing odometer is present, permitted for automatic use and free of review/redo requirements. Normalize `trip_a`/`trip_b` and `tripA`/`tripB` aliases.
- **P0** Distinguish an absent odometer, a visible unreadable display, and an unverified ground truth. Measure false positives on negatives and wrong rejection on readable images separately.
- **P1** Record display polygon, orientation, digital/mechanical subtype, units, fractional wheel, number of physical cells, readability, occlusion, illumination, blur and capture metadata.
- **P1** Label representative odometer, trip, clock, speed scale, fuel, temperature, RPM and printed-ID regions for training and error attribution.
- **P1** Double-review ambiguous or high-impact labels. Use independent visual transcription first, with adjudication when reviewers disagree.
- **P1** Sample normal routine submissions alongside known complaints and challenge images. Report subset metrics and sample counts.
- **P1** Record detection recall, full-digit crop coverage, ODO-vs-TRIP classification, orientation accuracy, digit error rate, digit count accuracy, decimal accuracy, unit accuracy and end-to-end exact match.
- **P1** Measure automatic-accept precision, wrong-accept rate, coverage, readable-image rejection, retake rate and abstention. Report confidence intervals and risk-versus-coverage curves.
- **P1** Attribute each failure to the first failing stage using detector-oracle crops, upright-oracle crops, ground-truth digit input and known decimal scale as controlled experiments.
- **P2** Track the marginal recovery yield and time per pass, recognizer, display type and image-quality band. Capture regressions and recovered correct cases as matched pairs.
- **P2** Freeze manifests, model hashes, flags, recognizer vocabulary and configuration in every benchmark result. Re-run the same image identities for comparison.

## 2. Input capture and image decoding

Sources: `main.py:40–104`, `main.py:292–335`, `analysis/pipeline.py:57–98`.

- **P0** Enforce compressed byte limits, maximum source dimensions and total decoded pixels consistently in both dashboard routes. Validate available image-header dimensions before allocating decoded pixels and isolate risky decodes.
- **P1** Preserve native color pixels for local display crops. Legacy retains a native image only for width above 960 and area at most four million pixels, while V2 caps width at 4096. Handle higher-resolution images through bounded native-region decoding or appropriately sized working copies.
- **P1** Resize against the longest side and total pixel budget for portrait, panorama and very tall images. Retain explicit transforms back to the source image.
- **P1** Standardize EXIF/mirrored orientation handling and test it across all supported decoders and upload formats. Annotation coordinates must follow the same convention.
- **P1** Evaluate quality locally on the detected display using digit height, effective resolution, visible borders, saturation, sharpness, motion blur and glare. Whole-frame averages can hide poor display pixels.
- **P1** Preserve low-resolution and noisy inputs as candidates with quality evidence. Apply retake policy based on readability, field identity and uncertainty.
- **P1** Supply actionable recapture instructions for clipped display edges, reflections, blur, excessive distance, upside-down images, and trip-only screens.
- **P2** Support an optional guided camera overlay with a live display box, focus check and capture-quality feedback.
- **P2** Detect multiple images or screenshots with irrelevant content, and explicitly handle HEIC or other formats if supported by the client contract.
- **P3** Evaluate burst-frame selection or alignment/fusion when the capture client can provide multiple views of the same stationary odometer.

## 3. Display localization and orientation

Sources: `analysis/detector.py:8–52`, `analysis/pipeline.py:215–375`, `analysis/reliability.py:263–333`, `analysis/odometer_localization.py`, `OdoOCR_Hybrid_Colab/README.md`.

- **P1** Benchmark YOLO26n and the current detector on identical annotated inputs. Explicitly validate the deployed ONNX input/output and preprocessing against its training/export configuration.
- **P1** Add detector proposals to the normal legacy processing path through a shared adapter. V2 already has optional detector recovery.
- **P1** Run a cheap upright localization attempt first and cardinal-rotation alternatives only when necessary. Preserve the best competing orientation/region hypotheses under a bounded budget.
- **P1** Rank orientation using readable ODO/TRIP/km/mi text, digit geometry, polarity, row direction and verified upright recognition. Detector score is only region evidence.
- **P1** In V2, change the orientation-loop break at `analysis/pipeline.py:272` to require task-specific sufficiency and meaningful evidence. The first populated parameter dictionary can lead to an early exit.
- **P1** Retain multiple high-value region candidates and use semantic evidence to disambiguate dashboards showing several numeric displays.
- **P1** Train with hard negatives that resemble display windows, especially speed ticks, clocks, trip displays, radio screens, fuel gauges and printed identifiers.
- **P1** Tune detector threshold, NMS, top-K and padding against complete-digit coverage, false region recall and end-to-end recognition yield. Current local wrapper uses 0.35 score, 0.45 NMS and up to three detections.
- **P1** Use asymmetric edge-aware padding around digit rows, preserving decimal separators and fractional wheels as well as the first and last digit.
- **P1** Keep separately associated label/context crops alongside tightly rectified number crops. This avoids losing ODO versus TRIP and unit evidence during cropping.
- **P1** Estimate perspective quadrilaterals from display borders, row baselines and local geometry. Reuse existing perspective correction and bypass unnecessary repeated resampling.
- **P1** Retain and evaluate 90°, 180°, 270° and fine-angle alternatives for challenging inputs. Include upside-down 6/9, vertical dashboard text and mirrored-image ambiguity in the evaluation.
- **P2** Revisit hard-coded crop centrality and lower-image exclusions (`candidate_regions` excludes groups below 78% of image height). Use source context to support genuinely off-center odometers.
- **P2** Compare full-frame localization with multi-scale or tiled detection for tiny displays in wide dashboard photographs.
- **P2** Compare axis-aligned boxes plus rectification with oriented-box and four-corner detector variants on oblique crops. Choose based on complete-digit recall and recognition accuracy.
- **P2** Consider a small display-type/orientation classifier or keypoint head when geometric inference proves insufficient.
- **P2** Track reversible transformations for crop, resize, orientation, padding and homography from every recognition input to original pixels. Share transform utilities between legacy and V2.
- **P3** Evaluate display segmentation or curved-surface correction for strongly slanted, curved or partly obscured mechanical windows.

## 4. Image preprocessing and recognition

Sources: `main.py:81–138`, `analysis/reliability.py:333–659`, `analysis/display_reconstruction.py`, `analysis/visual_pipeline.py`, `experiments/specialized_ocr`, `OdoOCR_Hybrid_Colab/README.md`.

- **P1** Use raw native-resolution display crops as the primary recognition input, then quality-dependent enhancements when evidence is incomplete or conflicting.
- **P1** Select enhancement by local display properties. The current global day/night split uses mean grayscale brightness of 75 and fixed gamma curves.
- **P1** Benchmark local CLAHE, illumination flattening, gamma, contrast stretch, inversion, noise reduction and mild sharpening independently. Discard transforms with no reproducible accuracy benefit.
- **P1** Keep original color for meaningful red/white wheel, LCD-color and contrast evidence. Normalize grayscale polarity only when needed by a specific recognizer.
- **P1** Avoid chaining unnecessary resizes or aggressive thresholding that can erase punctuation, thin strokes and LED segments. OCR every derived crop with source provenance.
- **P1** Compare the three existing hybrid modes under the same policy, dataset and hardware. Establish the localization benefit before attributing gains to OpenOCR.
- **P1** Fine-tune a lightweight numeric sequence recognizer on verified odometer crops with digits, decimal punctuation and masks for uncertain characters. Include varied lengths and aspect ratios. Keep contextual text OCR for identity and units.
- **P1** Retain character-level probabilities or CTC alternatives where supported. Use sequence confidence, minimum character confidence and ambiguous positions to route retries and review.
- **P1** Use recognition-only inference on rectified display crops rather than repeatedly running full-frame text detection for known valid regions.
- **P1** Validate recognizer dictionary, channels, normalization, dynamic width, blank token and output shape at startup. The OpenOCR experiment already documents its specific CTC contract.
- **P2** Compare a domain-specific CRNN/CTC model, a lightweight transformer recognizer and an odometer-fine-tuned recognition backbone using parameter count, accuracy, latency and memory.
- **P2** Compare greedy decoding with bounded beam search over digit/decimal hypotheses. Keep plausible alternatives and avoid forcing an expected mileage.
- **P2** Use fixture-based tests for confusing glyph pairs, such as 0/8, 1/7, 3/8, 5/6 and 6/9, across display families and orientations.
- **P2** Align and merge physically adjacent OCR tokens into a digit row only when separation, baseline, cell spacing and crop-boundary evidence support the merge.
- **P2** Compare a second recognizer only for disputed or low-quality crops. Measure independent error recovery as well as duplicated model errors.
- **P3** Evaluate tightly constrained deblur or super-resolution experiments against source-visible truth, with special checks for generated or altered digit strokes.

## 5. Mechanical odometers

Sources: `parsers/odometer.py:398–443`, `analysis/decimal_wheel.py`, `analysis/decimal_verification.py`, `analysis/digit_count.py`, `analysis/digit_segmentation.py`, `analysis/supporting_wheels.py`.

- **P0** Treat decimal placement and digit recognition as separate decisions. An ambiguous fractional-wheel scale requires review even when all six glyphs are confidently recognized.
- **P1** Detect mechanical wheel structure independently of surrounding analog speedometer landmarks. A digital LCD can sit inside an analog cluster.
- **P1** Verify the full end cell and adjacent cell boundaries at native resolution. Use separation, color/polarity, relative width, alignment, printed decimal marks and scale label evidence together.
- **P1** Train or calibrate decimal-wheel classification for integer drums, contrasting tenths wheels, same-color tenths wheels and unreadable last cells. Include examples of glare mimicking a contrasting wheel.
- **P1** Support 4-, 5-, 6-, 7-digit and other validated mechanical layouts without an automatic six-digit division rule.
- **P1** Re-read leftmost and rightmost cells separately when sequence and physical count disagree. Verify whether clipping, partial exposure or OCR omission caused the difference.
- **P1** Preserve leading zeroes and the fractional scale in the authoritative raw reading. Compare numeric value and physical transcription separately.
- **P1** Handle partially rolled mechanical wheels using visible cell boundaries and neighboring wheel state. Where the visible transition leaves two plausible digits, return reviewable alternatives.
- **P2** Evaluate the existing wheels-v3 model and digit-template/segmentation logic on independently reviewed footage or images. Gate each model by its validated display subtype.
- **P2** Calibrate segmentation using actual independently observed slot occupancy. Confirm that a reconstructed digit row still corresponds to visible original pixels.
- **P3** Train a compact multi-task mechanical wheel recognizer with digit, roll phase, visible fraction and decimal-wheel heads when enough verified wheel-level labels exist.

## 6. Digital odometers and LCDs

Sources: `analysis/display_reconstruction.py`, `analysis/digit_templates.py`, `analysis/digit_segmentation.py`, `analysis/adaptive_reconstruction.py`, `analysis/visual_verification.py`.

- **P1** Separate seven-segment, dot-matrix, full-font LCD/TFT and hybrid digital styles when selecting preprocessing or recognition strategies.
- **P1** Detect the actual digit row, its baseline and gaps. Include short totals and leading zeroes in training and evaluation.
- **P1** Resolve bright-on-dark and dark-on-bright polarity in local crops while preserving real decimal points and thousands separators.
- **P1** Train on missing/partially lit segments and real display ghosting. Use an explicit unreadable or ambiguous class for ambiguous glyphs.
- **P1** Recognize ODO, TOTAL, TRIP, A/B, km and mi context from the associated display before accepting a digital numeric string.
- **P2** Use seven-segment decoding as a secondary expert when observed segment structure is reliable. Evaluate it against generic sequence recognition for other display styles.
- **P2** Retest the existing adaptive reconstruction and template diagnostics on aligned crops and compare accepted-correct recovery with additional wrong acceptance.
- **P3** Investigate rolling-shutter/PWM scan artifacts and multi-frame recovery for supported capture workflows.

## 7. Dashboard semantics and candidate selection

Sources: `parsers/odometer.py:121–172, 320–395`, `analysis/dashboard.py`, `analysis/reliability.py:45–169`, `analysis/pipeline.py:160–213`, `analysis/validation.py`.

- **P0** Require localized evidence that a candidate is a total odometer before automatic use. Trip, clock, speed scale, fuel, temperature, gear, RPM and codes must compete as distinct identities.
- **P0** Prevent unresolved full-string conflicts, plausible partial strings and uncertain decimal scale from passing automatic acceptance.
- **P1** Bind ODO/TRIP labels and units to candidate rows with relative geometry, reading order and orientation. Global label presence in legacy ranking can reward an unrelated number.
- **P1** Replace overly strong fixed digit-length and magnitude priors with supported display-specific priors. Legacy filters some values below 10 and bounds trips below 10,000. Genuine new vehicles and long-range readings deserve dedicated tests.
- **P1** Handle contiguous labels, punctuation, OCR-split tokens and Unicode numerals while retaining original text and each proposed normalization.
- **P1** Represent unobserved distance units explicitly. Legacy defaults to km, so expose whether a unit was observed, inferred from a verified vehicle context or unknown.
- **P1** Compare same-region candidates through source polygons and aligned digit positions. Maintain alternatives from distinct regions when identity is unclear.
- **P1** Generalize prefix/suffix conflict handling for shortened strings, merged scale markings, repeated zeroes and mismatched fractional digits.
- **P1** Reconcile legacy family-aware support with V2 pass-based support. Repeated variations of the same recognition model provide correlated evidence and need bounded influence.
- **P1** Calibrate candidate-ranking features for local label association, full-digit coverage, independent recognizer evidence, plausible display geometry and competing candidates. Run feature ablation against verified data.
- **P2** Tighten unit and label association across several adjacent displays by evaluating a joint field-assignment model.
- **P2** Consider a compact learned candidate ranker only after obtaining enough positive and negative candidate labels. Preserve interpretable evidence and regression tests.
- **P2** Use optional trusted previous mileage and vehicle identity as anomaly signals for unexpected changes, rollover or unit changes. Require visual evidence and expose uncertainty for conflicting history.

## 8. Confidence, completeness and public API decisions

Sources: `main.py:154–270, 398–434`, `analysis/reliability.py:862–941`, `analysis/validation.py:357–636`, `tests/test_api.py`.

- **P0** Define field-specific automatic acceptance, manual review and retake states. Both current dashboard routes can return success when only a high-confidence trip is available. Preserve dashboard-wide success semantics where required and separately expose whether the odometer itself is accepted.
- **P0** Make the client-facing policy internally consistent. A medium result can receive legacy `success`, and a result with `requiresReview` can coexist with that status. Contract and integration tests should establish how consumers interpret every combination.
- **P0** Ensure each automatically accepted odometer has a complete reading, resolved decimal scale, valid identity and no unresolved conflicting reading. Keep candidate values available for human review only when the acceptance criteria fail.
- **P1** Establish a unified confidence representation for OCR score, detector score, geometry/completeness evidence, field identity, decimal scale and final acceptance probability. The current confidence values are heuristic.
- **P1** Calibrate final acceptance on a held-out labeled set, using a suitable calibration technique and per-display analysis. Select operating thresholds using the required wrong-accept target and coverage.
- **P1** Add explicit rejection reason codes for missing display, wrong field, low quality, unknown orientation, missing digits, ambiguous decimal, incompatible units and rival candidates.
- **P1** Provide physical digit string, decimal position or scale, observed units, normalized numeric value and review state per reading. Use exact decimal representation internally and a backward-compatible serializer.
- **P1** Include sufficient provenance in internal decision records to reproduce the winner, alternatives, ceiling, confidence version and crop geometry.
- **P1** Unify the acceptance policy between legacy and V2 through a shared validated decision object with compatibility serializers for their existing response schemas.
- **P2** Introduce documented `satisfied` semantics in a versioned contract if the odometer consumer requires that field. Validate the actual Java DTO, controller and adapter before changing the live integration.
- **P2** Keep human correction and recapture outcome data as auditable feedback for confidence calibration and failure sampling.

## 9. Recovery strategy, speed and memory

Sources: `analysis/reliability.py:1047–1335`, `analysis/additional_recovery/dispatcher.py`, `analysis/supporting_wheels.py`, `analysis/engine.py`, `main.py:345–480`.

- **P0** Establish a real end-to-end request deadline, covering queue wait, fetching, decode and OCR. The URL fetch timeout and optional recovery's cooperative budget cover only portions of the request.
- **P0** Move legacy synchronous OCR out of the async request handler into a bounded worker mechanism. Use consistent concurrency control for every entry point to the shared dashboard OCR session.
- **P1** Implement a deterministic escalation policy using evidence sufficiency, quality, suspected fault and remaining time. Easy images use a fast path, difficult cases consume bounded targeted recovery.
- **P1** Keep experimental additional recovery and visual replacement behind measured rollout gates. The existing recovery experiment showed zero exact improvements across 22 verified difficult cases with substantial added latency.
- **P1** Reuse original orientation, detector and rectification results within each request. Deduplicate equivalent crops, transforms and OCR calls using request-local caches.
- **P1** Batch compatible recognition-only crops by shape or aspect ratio where the inference backend supports it.
- **P1** Apply lightweight preprocessing and detector work before costly full-frame multi-orientation OCR whenever the controlled benchmark supports that schedule.
- **P1** Account for all fallback invocations with a single budget. The existing dispatcher has stage quotas, and other code paths require consistent accounting.
- **P1** Remove avoidable duplicate model initialization where the bill and dashboard workloads can safely reuse OCR models. Otherwise isolate heavyweight bill workers from time-sensitive odometer workers.
- **P1** Configure ONNX Runtime and OpenCV intra/inter-operation threads and worker count against the actual server's available CPUs and RAM. Measure oversubscription and concurrent throughput.
- **P1** Profile cold startup, warm requests, remote fetch, decode, detection, OCR, recovery, postprocessing, serialization, RSS and peak allocation under load.
- **P2** Benchmark ONNX graph optimization, INT8 quantization and lightweight model exports against accuracy and memory, especially small digits and decimals.
- **P2** Replace unconditional per-pass console output with configurable structured logging. Sample expensive visual traces and encode artifacts only when debugging.
- **P2** Use bounded per-request memory, release unnecessary intermediate frames and avoid precomputing unused rotated images. Verify memory behavior under concurrent large uploads.
- **P2** Consider a short-lived cache for identical authorized requests with model/configuration-aware keys and data retention suitable for the service.
- **P2** Benchmark CPU and GPU execution on the target deployment where both are viable. Choose by end-to-end cost, throughput and latency.

## 10. Security, deployment and operational correctness

Sources: `server_config.py`, `main.py:40–79, 337–480`, `bill_ocr.py:20–35, 538–743`, `requirements.txt`, `tests/test_service_contract.py`.

- **P0** Restrict dashboard URL downloads to approved storage hosts or another explicitly trusted fetch policy. `fetch_image_from_url` currently accepts any absolute HTTP(S) hostname and uses default redirection behavior. Validate redirects and resolved network destinations as part of the chosen policy.
- **P0** Enable environment-driven authentication for deployed service configurations. `verify_api_key` currently returns unconditionally. Protect both bill routes as well as dashboard routes, since the bill router currently has no auth dependency.
- **P0** Apply request/body/pixel/page limits before expensive allocations and processing, and enforce queue capacity, timeouts and rate limits. Use consistent HTTP errors across paths.
- **P0** Resolve the current failing service-contract test (`tests/test_service_contract.py:26`). Filter route objects by their supported attributes and verify auth enforcement through actual HTTP requests on every protected route.
- **P1** Add explicit PyMuPDF and Requests runtime dependencies to the service requirements, since `bill_ocr.py` imports both and `main.py` loads that router. Lock and test the deployment dependency set in a clean environment.
- **P1** Use environment configuration for host/port, paths, model versions, thresholds and feature switches. Validate incompatible or malformed settings at startup, and provide reproducible defaults.
- **P1** Pin model artifacts with checksums, architecture/decoder compatibility metadata, dictionary hashes and documented artifact provenance.
- **P1** Provide health/readiness distinctions, including engine and detector availability, loaded model versions and startup failure. `/health` currently returns a static success description.
- **P1** Create structured request IDs, timings, acceptance/review reasons, model versions and aggregate metrics. Redact presigned URL query parameters and avoid exposing customer images, filenames or full OCR text in routine logs.
- **P1** Separate user-facing error messages from internal exception details. Use accurate status codes for upstream failures, unsupported content, payload limits, timeout and overload.
- **P1** Validate a clean, reproducible service build, run API/real-image regression checks in CI and measure memory and load on the deployment target.
- **P1** Roll out model or policy changes initially in shadow mode, compare on paired traffic, use a controlled canary and retain a rollback model/configuration.
- **P2** Establish dataset, debug-output and inference-result retention rules, deletion workflows and controlled access to customer data. Keep diagnostic image generation opt-in for operations.
- **P2** Confirm model and dataset licensing for the intended deployment and maintain a model provenance inventory. Use the existing local license documentation as the starting record.
- **P2** Track dependency compatibility, including the current unit-test route issue and the runtime deprecation warnings for `fitz` and TestClient's HTTP client adapter. Upgrade on a tested schedule.

## 11. Code organization and test coverage

Sources: `main.py`, `analysis/pipeline.py`, `analysis/validation.py`, `analysis/reliability.py`, `parsers/odometer.py`, `tests/`, `OCR_IMPLEMENTATION_AUDIT/13_EXISTING_VS_NEW_PIPELINE.md`.

- **P1** Introduce shared typed representations for image frames, source transforms, detections, reading hypotheses, confidence evidence and final decisions. Retain raw evidence through the pipeline.
- **P1** Reuse existing localization, perspective correction, semantic filtering, decimal verification and recovery logic across API versions. Migrate component by component with paired regression checks.
- **P1** Centralize acceptance thresholds, domain rules, model and quality settings with explicit versioning, validated ranges and per-display applicability.
- **P1** Put detector and recognizer interfaces behind interchangeable adapters, using the existing `analysis/engine.py` protocol and hybrid runner as starting points.
- **P1** Add integration tests on representative real labeled images covering true integer drums, decimal drums, new vehicles, short totals, trip-only displays, negatives, inverted displays, glare, clipping and low-resolution digits.
- **P1** Add client-contract tests for all accepted/review/retake combinations, deprecated aliases and missing/unknown unit or decimal values.
- **P1** Add concurrency tests spanning dashboard and bill routes, with size limits, overload, worker timeout and session safety exercised.
- **P2** Add property tests for transform round trips, numeric parsing, crop bounds and normalization. Test independently observed digits and physical completeness against source pixels.
- **P2** Check parser and fallback reachability, then archive superseded snapshots in a version-control history or an explicitly separated experiment archive. The root currently has no Git metadata and contains checkpoint copies near runtime modules.
- **P2** Reduce repeated evidence calculation and ranking logic. Keep experiments behind well-defined interfaces and explain the prerequisites for feature flags.
- **P2** Maintain a short service architecture document that describes both API schemas, loading behavior, decision policy, artifacts and reproducible benchmark commands.

## 12. Bill and PDF OCR improvements

Sources: `bill_ocr.py:37–116, 180–389, 467–607`, `bill_parser.py`, `requirements.txt`.

- **P0** Use the same authentication, resource, timeout, and error-handling policy as dashboard OCR. Validate PDF render dimensions before calling `get_pixmap`, which currently allocates before checking the pixel cap.
- **P1** Use page-region text coverage, text-layer quality and field presence to decide embedded PDF text versus OCR. Current selection uses at least 30 embedded text characters, which can miss scanned content in mixed pages.
- **P1** Render scanned pages at quality-dependent resolution within page and document memory budgets. `fitz.Matrix(2.0, 2.0)` scales ordinary PDF coordinates to approximately 144 DPI.
- **P1** Add document perspective rectification, border detection and dewarping for photographed receipts. Use document-specific blur, exposure and cropped-edge checks.
- **P1** Route handwritten bills to a verified handwriting-capable recognizer when evidence supports that classification. The current written mode still uses general RapidOCR and emits a warning.
- **P1** Extend layout extraction for multiline descriptions, merged cells, multiple taxes, discounts, freight, rounding and receipt formats. Preserve the source spans for extracted field values.
- **P1** Represent amounts with exact decimal arithmetic and currency. Validate item quantities/rates, line totals, subtotal, discounts, tax and document total with explicit rounding tolerance and reason codes.
- **P1** Calibrate field confidence and document acceptance using verified invoices. The current document confidence tier uses completeness and arithmetic consistency, with fixed synthetic numeric tiers for `satisfied` evaluation.
- **P1** Evaluate field exact match, line-item completeness, arithmetic validation, date format and currency accuracy by vendor/template and PDF type.
- **P2** Avoid decoding the same uploaded raster once for file-type detection and again for processing. Identify supported formats consistently and decode once through a shared bounded handler.
- **P2** Stitch line items and headers across pages while preserving page provenance. Add multi-page, mixed-content, corrupt and password-protected fixtures.
- **P2** Improve return payloads with per-field evidence, confidence, machine-readable warnings and stable public schemas. Make raw pages an explicitly requested diagnostic output if the consumer permits it.
- **P2** Compare layout-aware parsing or a lightweight table-structure model on invoices where regex and positional logic fail.

## 13. Proposed default execution flow after validation

1. Bounded authenticated upload/download and source image normalization.
2. Native-pixel retention, display quality screening and lightweight detector proposals.
3. Upright candidate search with source-coordinate transforms and semantic context.
4. Padded high-resolution crop and perspective normalization.
5. Domain-trained numeric recognition, with contextual full-frame OCR for ODO/TRIP/unit identity and bounded fallback proposals.
6. Display-type-specific handling for mechanical wheels or digital numbers, preserving digit strings and decimal scale.
7. Physically matched hypothesis consolidation, completeness checks, semantic exclusions and rival detection.
8. Calibrated automatic acceptance, manual review or retake decision with clear per-field status.
9. Compatible API serialization, sampled diagnostics, timing and correction feedback.

## 14. Recommended implementation order and exit criteria

| Phase | Work | Evidence required for completion |
|---|---|---|
| 1 | Fix field-specific acceptance, evaluation counting, service-contract error, resource bounds and authentication/fetch policy | Contract tests and adversarial/negative inputs, correct distinction between accepted readings and tentative outputs |
| 2 | Complete/reconcile annotations and model-independent error attribution | Verified labels, grouped partitions, frozen independent test, repeatable stage-level metrics |
| 3 | Integrate and evaluate detector proposal, native crops and rectification | Higher complete-digit region recall and exact match at comparable wrong-accept risk |
| 4 | Compare/fine-tune numeric recognizers and mechanical/digital specialists | Paired accuracy and decimal improvements, preserved controls, measured compute cost |
| 5 | Calibrate field identity, completeness and accept/review thresholds | Higher accepted-correct coverage at the agreed automatic-error target, verified on unseen prospective data |
| 6 | Optimize pass scheduling, CPU threads, memory and diagnostics | Measured P50/P95/P99 latency, peak memory and throughput on deployment hardware |
| 7 | Consolidate shared policies, stabilize API integration and roll out | Real client contract verified, shadow/canary comparison, traceable model version and rollback |

The largest expected accuracy opportunity is the combination of better ground truth, complete display localization, a task-specific recognizer, and separately validated decimal/identity decisions. Detecting a rectangle is only one stage of the end-to-end problem. The impact of individual improvements requires controlled measurements.

This is a source and evidence review, including one fresh local unit-test run. Historical benchmarks were read as recorded. Production source, model artifacts, annotations, dependencies and deployment configuration were left intact. The backlog deliberately includes conditional experiments so that promising techniques can be assessed without an unsupported accuracy claim.
