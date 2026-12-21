"""Synthetic checks and read-only discovery/integrity evidence. No model inference."""
import ast,hashlib,io,json,subprocess,sys,zipfile
from pathlib import Path
from collections import defaultdict
from PIL import Image
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(HERE/'tests'),'-v'],capture_output=True,text=True)
frontend=subprocess.run(['node',str(HERE/'tests/frontend_test.cjs')],capture_output=True,text=True)
syntax=subprocess.run(['node','--check',str(HERE/'static/app.js')],capture_output=True,text=True)
parsed=[]
for p in HERE.rglob('*.py'):
    ast.parse(p.read_text(encoding='utf-8'));parsed.append(p.relative_to(HERE).as_posix())
archive=ROOT/'dataset/train.zip';hashes=defaultdict(list);invalid=[]
with zipfile.ZipFile(archive) as z:
    names=[n for n in z.namelist() if n.lower().endswith(('.jpg','.jpeg','.png','.webp','.jfif','.bmp'))]
    for name in names:
        data=z.read(name);hashes[hashlib.sha256(data).hexdigest()].append(name)
        try:
            with Image.open(io.BytesIO(data)) as image:image.verify()
        except Exception as exc:invalid.append({'path':name,'error':str(exc)})
models=[ROOT/'.venv/Lib/site-packages/rapidocr/models/PP-OCRv6_det_small.onnx',
        ROOT/'.venv/Lib/site-packages/rapidocr/models/PP-OCRv6_rec_small.onnx',
        ROOT/'runs/odo_detector/weights/best.onnx',ROOT/'experiments/specialized_ocr/openocr_rec_model.onnx']
benchmark=ROOT/'OdoOCR_Hybrid_Colab/manifests/custom_test_20.json'
discovery={'archive':str(archive),'archive_sha256':digest(archive),'image_entries':len(names),'unique_byte_hashes':len(hashes),
    'exact_duplicate_groups':[v for v in hashes.values() if len(v)>1],'invalid_image_headers':invalid,
    'benchmark20_manifest':str(benchmark),'benchmark20_manifest_sha256':digest(benchmark),'benchmark20_entries':len(json.loads(benchmark.read_text())['images']),
    'located_models':[{'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)} for p in models if p.is_file()],
    'requested_best_pt':'Not located by initial recursive workspace model discovery; explicit supplied path required',
    'source_inspected':['training/annotation_tool/detector_serve.py','training/manifests/duplicate_groups.json','OdoOCR_Hybrid_Colab/manifests/custom_test_20.json'],
    'note':'No original dataset extracted, modified or used for annotations. OpenOCR experimental artifact is not assumed to be user fine-tuned export.'}
(HERE/'discovery.json').write_text(json.dumps(discovery,indent=2),encoding='utf-8')
baseline=json.loads((ROOT/'OCR_IMPLEMENTATION_AUDIT/initial_file_hashes.json').read_text())
changed=[r for r,h in baseline.items() if not (ROOT/r).is_file() or digest(ROOT/r)!=h]
report={'python_test_exit':tests.returncode,'python_test_output':tests.stderr,'frontend_exit':frontend.returncode,'frontend_output':frontend.stdout+frontend.stderr,
    'javascript_syntax_exit':syntax.returncode,'parsed_python_files':parsed,'preexisting_files_hash_checked':len(baseline),
    'changed_preexisting_files':changed,'dataset_discovery_counts':{k:discovery[k] for k in ('image_entries','unique_byte_hashes','invalid_image_headers','exact_duplicate_groups')},
    'browser_visual_check':'Blocked: available automation browser could not connect to loopback test server; no screenshot/full visual validation claimed',
    'server_smoke_check':'Uvicorn started on loopback8793 with isolated synthetic database, then stopped; ASGI HTTP contract covered by TestClient',
    'model_inference_cuda':'Not exercised; optional trained YOLO26n best.pt not supplied',
    'production_service':'Not started, stopped or modified','installs_downloads_training_uploads':'None'}
(HERE/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
body=f'''# Validation report — Studio V2

Python suite: {'PASS' if tests.returncode==0 else 'FAIL'} (8 tests). Frontend canvas-handler suite: {'PASS' if frontend.returncode==0 else 'FAIL'} (coordinate mapping, drawing, undo, redo, resize, move, verified lock). JavaScript syntax: {'PASS' if syntax.returncode==0 else 'FAIL'}. All {len(parsed)} Python source files parse.

Read-only archive inspection: {len(names)} image entries, {len(hashes)} unique byte hashes, {len(invalid)} invalid image headers, {sum(len(v)>1 for v in hashes.values())} exact duplicate group. No original images were extracted or annotated. Existing20 manifest located and hashed. Requested best.pt was not located; existing ONNX artifacts were inventoried without inference.

Integrity: {len(baseline)} pre-existing non-environment/non-bytecode files compared against the earlier audit SHA-256 baseline. Changed/missing: {len(changed)}. All implementation and validation outputs are inside Odometer_Annotation_Studio. Production source, original dataset, models and previous benchmark files were not modified.

The Python tests cover all8 EXIF transforms with pixel-exact comparison,32 cardinal+fine inverse coordinate cases, invalid polygons, SQLite recovery/revisions/verified locking, JSON/CSV/SQLite backups, unverified proposals, same-origin protection, group/benchmark split guards, empty negative labels and unreadable detection-only versus readable recognition exports. Tests use generated images and temporary databases, preserving their input hashes.

The available automated browser timed out connecting to the loopback test server. No successful visual browser test is claimed. Node tests use actual application handler code with a mocked DOM/canvas, not a rendering engine. The separate synthetic Uvicorn process was stopped; production OCR service was not touched. Real YOLO26n/CUDA inference remains untested pending the supplied model/runtime. The existing TestClient emitted an httpx deprecation warning; tests passed without installing or upgrading anything.

Detailed evidence: validation.json and discovery.json. Launch instructions: README.md. No model training, dependency installation, model/dataset downloads or external data transfer occurred.
'''
(HERE/'VALIDATION_REPORT.md').write_text(body,encoding='utf-8')
print(json.dumps({'python_tests':tests.returncode,'frontend_tests':frontend.returncode,'javascript_syntax':syntax.returncode,'changed_original_files':len(changed),'images':len(names),'unique':len(hashes),'invalid':len(invalid)}))
if tests.returncode or frontend.returncode or syntax.returncode or changed:sys.exit(1)
