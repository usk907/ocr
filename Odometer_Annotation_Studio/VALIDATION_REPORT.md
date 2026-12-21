# Validation report — Studio V2

Python suite: PASS (8 tests). Frontend canvas-handler suite: PASS (coordinate mapping, drawing, undo, redo, resize, move, verified lock). JavaScript syntax: PASS. All 6 Python source files parse.

Read-only archive inspection: 878 image entries, 877 unique byte hashes, 0 invalid image headers, 1 exact duplicate group. No original images were extracted or annotated. Existing20 manifest located and hashed. Requested best.pt was not located; existing ONNX artifacts were inventoried without inference.

Integrity: 19359 pre-existing non-environment/non-bytecode files compared against the earlier audit SHA-256 baseline. Changed/missing: 0. All implementation and validation outputs are inside Odometer_Annotation_Studio. Production source, original dataset, models and previous benchmark files were not modified.

The Python tests cover all8 EXIF transforms with pixel-exact comparison,32 cardinal+fine inverse coordinate cases, invalid polygons, SQLite recovery/revisions/verified locking, JSON/CSV/SQLite backups, unverified proposals, same-origin protection, group/benchmark split guards, empty negative labels and unreadable detection-only versus readable recognition exports. Tests use generated images and temporary databases, preserving their input hashes.

The available automated browser timed out connecting to the loopback test server. No successful visual browser test is claimed. Node tests use actual application handler code with a mocked DOM/canvas, not a rendering engine. The separate synthetic Uvicorn process was stopped; production OCR service was not touched. Real YOLO26n/CUDA inference remains untested pending the supplied model/runtime. The existing TestClient emitted an httpx deprecation warning; tests passed without installing or upgrading anything.

Detailed evidence: validation.json and discovery.json. Launch instructions: README.md. No model training, dependency installation, model/dataset downloads or external data transfer occurred.
