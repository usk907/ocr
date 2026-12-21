"""Generate source-only notebook/config, validate, then archive explicit sources."""
import ast, hashlib, json, subprocess, sys, zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
config={'mode':'rapidocr_baseline','pipeline_policy':'legacy',
    'dataset_root':'/absolute/local/dataset','manifest':'manifests/custom_test_20.json',
    'output':'/absolute/local/results/new_run','full_dataset':False,'authorize_full_878':False,
    'rapidocr':{'det_path':'/absolute/local/PP-OCRv6_det_small.onnx','rec_path':'/absolute/local/PP-OCRv6_rec_small.onnx',
                'cls_path':'/absolute/local/ch_ppocr_mobile_v2.0_cls_mobile.onnx'},
    'yolo':{'path':'/absolute/local/trained_yolo26n.pt','confidence':.35,'iou':.45,'classes':[0],'device':'cpu'},
    'openocr':{'path':'/absolute/local/finetuned_openocr.onnx','dictionary':'/absolute/local/matching_dict.txt',
               'height':48,'min_width':320,'output_kind':'probabilities'}}
(HERE/'config.example.json').write_text(json.dumps(config,indent=2))
(HERE/'manifests').mkdir(exist_ok=True)
(HERE/'manifests/README.md').write_text('''# Required private manifests (not supplied)

Place your exported `custom_test_20.json` here, or choose its absolute path in the notebook. The file must contain the exact20 previously tested samples in original array order. No substitute has been generated. Supported forms: a JSON array of relative path strings, an array of objects with filename and relative_path, or an object with exactly one images/samples array. Object paths may use relative_path, dataset_relative_path or path (exactly one). Optional sha256 is checked. Filename, if supplied, must match the path basename. Order is never sorted. Duplicate resolved paths, missing files, escaping paths, bad counts and invalid JSON fail before model initialization. On Colab upload the manifest only after company/user authorization, using the optional upload cell; data images remain separately supplied. The full dataset requires a separate878-entry manifest and two explicit flags. All three modes use one frozen preflight identity.
''',encoding='utf-8')
def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)}
def code(s):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(keepends=True)}
cells=[md('''# OdoOCR Hybrid Colab benchmark

Proprietary source and data: obtain explicit authorization **before** transferring anything to Google Colab/Drive. No transfer, dependency installation, training or model download is automatic. Run locally instead when external transfer is not authorized. Read README.md for preserved rules and extraction limits.

Manual setup, only in an approved environment: provision a compatible Python runtime. If explicitly desired, install the listed versions yourself with `python -m pip install -r requirements.txt`; YOLO additionally needs a compatible explicitly selected Ultralytics version. This notebook executes no installation command. Provide all weights locally. The 20-image manifest must be your exported `manifests/custom_test_20.json`; no sampling or replacements occur.
'''),code('''from pathlib import Path
import json, subprocess, sys, copy
EXTERNAL_TRANSFER_AUTHORIZED = False  # Set only after explicit authorization was obtained.
if not EXTERNAL_TRANSFER_AUTHORIZED:
    raise PermissionError("Obtain explicit authorization before transferring or using proprietary source/data in Colab")
PACKAGE_ROOT = Path('/content/OdoOCR_Hybrid_Colab')  # Explicit extracted local path.
assert (PACKAGE_ROOT / 'runner.py').is_file(), 'Set PACKAGE_ROOT to the extracted package'
'''),md('''## Exact20 manifest

Provide the manifest exported from the original Colab `samples` variable. Preserve its array order. If it is already on the runtime, set MANIFEST_20 below. Otherwise the optional cell lets you select the local exported manifest; it uploads only when explicitly enabled. Do not upload until authorized. No substitute manifest is generated.
'''),code('''UPLOAD_MANIFEST_NOW = False
if UPLOAD_MANIFEST_NOW:
    if not EXTERNAL_TRANSFER_AUTHORIZED:
        raise PermissionError('External transfer not authorized')
    from google.colab import files
    uploaded = files.upload()  # Explicitly select custom_test_20.json, no images/weights.
    if set(uploaded) != {'custom_test_20.json'}:
        raise ValueError('Select exactly custom_test_20.json')
    destination = PACKAGE_ROOT / 'manifests' / 'custom_test_20.json'
    if destination.exists():
        raise FileExistsError('Manifest already exists; inspect it before replacing it manually')
    destination.write_bytes(uploaded['custom_test_20.json'])
'''),code('''DATASET_ROOT = Path('/content/private_dataset')  # Existing original878 images, read-only inputs.
MANIFEST_20 = PACKAGE_ROOT / 'manifests' / 'custom_test_20.json'
MANIFEST_878 = Path('/content/private_manifests/full_878.json')  # Separate explicit manifest.
OUTPUT_ROOT = Path('/content/private_results')  # Must be outside DATASET_ROOT.
CONFIG = json.loads((PACKAGE_ROOT / 'config.example.json').read_text())
CONFIG['dataset_root'] = str(DATASET_ROOT)
CONFIG['pipeline_policy'] = 'legacy'  # Same policy across all modes; optional 'v2'.
CONFIG['rapidocr'] = {
    'det_path': '/content/private_models/PP-OCRv6_det_small.onnx',
    'rec_path': '/content/private_models/PP-OCRv6_rec_small.onnx',
    'cls_path': '/content/private_models/ch_ppocr_mobile_v2.0_cls_mobile.onnx',
}
CONFIG['yolo']['path'] = '/content/private_models/trained_yolo26n.pt'
CONFIG['yolo']['classes'] = [0]  # Your actual odometer class IDs.
CONFIG['yolo']['device'] = 'cpu'
CONFIG['openocr']['path'] = '/content/private_models/finetuned_openocr.onnx'
CONFIG['openocr']['dictionary'] = '/content/private_models/matching_dict.txt'
CONFIG['openocr']['output_kind'] = 'probabilities'  # Explicit export contract, or 'logits'.
'''),code('''# Preflight is mandatory and reads every referenced image before any model initialization.
sys.path.insert(0, str(PACKAGE_ROOT))
from manifest import preflight
IDENTITY_20 = preflight(DATASET_ROOT, MANIFEST_20, 20)
print(json.dumps({k:v for k,v in IDENTITY_20.items() if k != 'images'}, indent=2))
print('\\n'.join(f"{r['index']:02d} {r['relative_path']} {r['sha256']}" for r in IDENTITY_20['images']))
'''),code('''def run_mode(mode, manifest, identity, *, full=False, authorize_full=False):
    cfg = copy.deepcopy(CONFIG)
    cfg.update(mode=mode, manifest=str(manifest), full_dataset=full,
               authorize_full_878=authorize_full,
               expected_manifest_sha256=identity['manifest_sha256'],
               expected_ordered_dataset_sha256=identity['ordered_dataset_sha256'])
    destination = OUTPUT_ROOT / ('full878' if full else 'custom20') / mode
    if destination.exists():
        raise FileExistsError(f'Use a new OUTPUT_ROOT; results already exist: {destination}')
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    cfg['output'] = str(destination)
    config_path = OUTPUT_ROOT / (('full878_' if full else 'custom20_') + mode + '.json')
    config_path.write_text(json.dumps(cfg, indent=2))
    subprocess.run([sys.executable, '-B', str(PACKAGE_ROOT/'runner.py'), '--config', str(config_path)],
                   cwd=PACKAGE_ROOT, check=True)
    return destination

RUN_20_NOW = False
MODES = ['rapidocr_baseline', 'yolo_rapidocr', 'yolo_openocr']  # Same ordered manifest and frozen hashes.
if RUN_20_NOW:
    for mode in MODES:
        run_mode(mode, MANIFEST_20, IDENTITY_20)
'''),md('''## Full878 benchmark — separate explicit selection

This does not run after20 automatically. Supply a separate unique878-entry manifest. Both flags must be true. New inference does not alter original images. Results/diagnostic images are confidential and remain in the selected runtime output directory.
'''),code('''RUN_FULL_878 = False
AUTHORIZE_FULL_878 = False
if RUN_FULL_878:
    if not AUTHORIZE_FULL_878:
        raise PermissionError('Set AUTHORIZE_FULL_878 explicitly for the separate full run')
    identity_878 = preflight(DATASET_ROOT, MANIFEST_878, 878)
    for mode in MODES:
        run_mode(mode, MANIFEST_878, identity_878, full=True, authorize_full=True)
'''),code('''# Inspect already-generated diagnostics; no inference or transfer here.
SHOW_DIAGNOSTIC = False
DIAGNOSTIC_MODE = 'rapidocr_baseline'
if SHOW_DIAGNOSTIC:
    from IPython.display import display, Image
    results = OUTPUT_ROOT / 'custom20' / DIAGNOSTIC_MODE / 'results.jsonl'
    first = json.loads(results.read_text().splitlines()[0])
    if first.get('diagnostic'):
        display(Image(filename=first['diagnostic']))
    else:
        print(first)
''')]
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':cells}
for i,c in enumerate(cells):c['id']=f'odo-hybrid-{i:02d}'
(HERE/'OdoOCR_Hybrid_Colab.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf-8')
imports=[]
for p in (HERE/'legacy').rglob('*.py'):
    tree=ast.parse(p.read_text(encoding='utf-8-sig'))
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom)):imports.append({'module':p.relative_to(HERE).as_posix(),'line':n.lineno,'import':ast.unparse(n)})
(HERE/'DEPENDENCY_CLOSURE.json').write_text(json.dumps({'imports':imports,'omitted_assets':['private real template crops/manifest','VisionState weights','RapidOCR weights','YOLO weights','OpenOCR weights/dictionary','private dataset/labels/manifests'],'runtime_libraries':['numpy','cv2','rapidocr','onnxruntime','PIL'],'optional_library':'ultralytics'},indent=2))
# Meaningful checks using stub models only, never production service/model initialization.
tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(HERE/'tests'),'-v'],capture_output=True,text=True)
syntax=[]
for p in HERE.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'));syntax.append(p.relative_to(HERE).as_posix())
for c in cells:
    if c['cell_type']=='code':ast.parse(''.join(c['source']))
provenance=json.loads((HERE/'SOURCE_PROVENANCE.json').read_text())
changed=[]
for item in provenance:
    p=ROOT/item['source']
    if item['extraction']=='byte-for-byte':
        if hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']:changed.append(item['source'])
    else:
        text='\n'.join(p.read_text().splitlines()[item['start']-1:item['end']])
        if hashlib.sha256(text.encode()).hexdigest()!=item['sha256']:changed.append(item['source']+':'+item['symbol'])
validation={'tests_exit_code':tests.returncode,'test_summary':tests.stderr[-2400:],
            'python_files_parsed':len(syntax),'notebook_code_cells_parsed':sum(c['cell_type']=='code' for c in cells),
            'production_source_changed':changed,'real_model_inference':'Not run; trained artifacts/manifest not supplied',
            'manifest20':'Not supplied; required from original Colab samples, no substitute generated',
            'automatic_installs_downloads_uploads_training':'None'}
(HERE/'VALIDATION.json').write_text(json.dumps(validation,indent=2))
if tests.returncode or changed:raise RuntimeError('Validation failed; inspect VALIDATION.json')
allowed=['README.md','requirements.txt','SOURCE_PROVENANCE.json','DEPENDENCY_CLOSURE.json','config.example.json',
    'VALIDATION.json','PRODUCTION_INTEGRITY.json','OdoOCR_Hybrid_Colab.ipynb','adapters.py','runner.py','geometry_trace.py','manifest.py',
    'manifests/README.md','tests/test_package.py']
allowed += [p.relative_to(HERE).as_posix() for p in (HERE/'legacy').rglob('*.py')]
archive=HERE/'OdoOCR_Hybrid_Colab_source_only.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for r in sorted(allowed):z.write(HERE/r,'OdoOCR_Hybrid_Colab/'+r)
    assert not any(Path(n).suffix.lower() in ('.onnx','.pt','.pth','.png','.jpg','.jpeg','.webp') for n in z.namelist())
archive_info={'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'files':len(allowed),'bytes':archive.stat().st_size,'entries':sorted(allowed)}
(HERE/'ARCHIVE_MANIFEST.json').write_text(json.dumps(archive_info,indent=2))
print(json.dumps({k:v for k,v in validation.items() if k!='test_summary'}));print('ZIP:',archive,'bytes',archive.stat().st_size)
