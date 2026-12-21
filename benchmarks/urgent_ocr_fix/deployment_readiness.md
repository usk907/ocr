# Deployment readiness

The acceptance safeguards are active by default. They require review when a clean crop conflicts with noisy ambiguous parent evidence, differing integer/tenths interpretations, missing-wheel evidence, or a zero final wheel that OCR also reads as a shorter integer. They preserve the numerical reading and existing confidence score.

Experimental selection requires OCR_EXPERIMENTAL_RANKING=1. Its default is disabled. The final benchmark enabled the flag. Recovered selections require review. The existing benchmark labels remain provisional and the model scores are uncalibrated. A zero false-acceptance count applies to this labeled development sample.

The adapter reads the existing local experiments/specialized_ocr/wheels-v3.onnx, verifies SHA-256 2f992ef69f80b2bc14d268ad24ffc57ab12628af35c09361ce21b76060cfc663 and reuses a lazy CPU session. At most three eligible mechanical crop evaluations run per request, with separate short-prefix crop confirmation for eligible digital evidence. The previous Apache-2.0 license evidence remains in the experimental research folder.

The full 53-image numerical safeguard and 54-failure sweep are recorded here. Model errors are isolated and default operation does not initialize the model. API contracts and service deployment configuration were preserved.

