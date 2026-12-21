import ast, csv, hashlib, json, os, re, subprocess
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'OCR_IMPLEMENTATION_AUDIT'
files=sorted(p for p in ROOT.rglob('*') if p.is_file() and OUT not in p.parents)
def rel(p): return p.relative_to(ROOT).as_posix()
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
baseline={rel(p):digest(p) for p in files if '.venv' not in p.parts and '__pycache__' not in p.parts}
(OUT/'initial_file_hashes.json').write_text(json.dumps(baseline,indent=2))
def git():
    p=subprocess.run(['git','status','--porcelain=v1'],cwd=ROOT,capture_output=True,text=True)
    return {'exit_code':p.returncode,'output':p.stdout,'error':p.stderr.strip()}
initial_git=git()
texts={}; trees={}; coverage=[]; errors=[]
for p in files:
    r=rel(p); ext=p.suffix.lower()
    if '.venv' in p.parts:
        reason='Dependency installation: path/size enumerated; selected OCR metadata inspected separately'
    elif '__pycache__' in p.parts: reason='Bytecode: skipped; Python source preferred'
    elif ext in ('.py','.json','.yaml','.yml','.toml','.ini','.cfg','.md','.txt','.log','.csv','.bak','.ps1','.bat','.sh'):
        try:
            s=p.read_text(encoding='utf-8-sig',errors='replace'); texts[r]=s
            reason='Full text read and indexed automatically; semantic review only for files discussed in reports'
            if ext=='.py':
                try: trees[r]=ast.parse(s)
                except SyntaxError as e: errors.append({'file':r,'error':str(e)}); reason+='; AST parse failed'
        except OSError as e: reason='Unreadable: '+type(e).__name__
    elif ext in ('.onnx','.pt','.pth'): reason='Model artifact: hashed and sized; ONNX graph metadata inspected separately; checkpoint not deserialized'
    else: reason='Binary/media/data: path, size and non-dependency hash recorded; image pixels not reviewed'
    coverage.append((r,p.stat().st_size,reason))

def status(r):
    if 'backup' in r.lower() or '/source_' in r or 'checkpoint' in r or r.endswith('.bak'): return 'Legacy snapshot; runtime reachability unverified'
    if r.startswith(('experiments/','training/')): return 'Experimental/training; not service entry point'
    if r.startswith(('benchmarks/','tests/')) or r=='local_batch_test.py': return 'Test/benchmark; not service entry point'
    if r.startswith('analysis/additional_recovery/') or r in ('analysis/targeted_recovery.py','analysis/supporting_wheels.py','analysis/adaptive_reconstruction.py','analysis/visual_pipeline.py','analysis/visual_verification.py','analysis/display_reconstruction.py','analysis/digit_templates.py','analysis/digit_segmentation.py','analysis/digit_count.py','analysis/decimal_verification.py','analysis/odometer_localization.py'): return 'Optional/experimental; caller and environment gate apply'
    return 'Active service module; individual branch reachability conditional'

def cat(r,fn,code):
    t=(fn+' '+code).lower()
    if any(x in t for x in ('getenv','session','thread','cache','perf_counter','budget')): return 'PER'
    if any(x in t for x in ('rotate','rotation','deskew','affine','perspective','homography','tilt','orientation')): return 'ROT'
    if any(x in t for x in ('clahe','threshold(','morphology','cvtcolor','gaussian','resize','imdecode','bilateral','medianblur','lut(')): return 'PRE'
    if 'decimal' in r or 'wheel' in r or 'mechanical' in r: return 'MEC'
    if 'digital' in r: return 'DIG'
    if any(x in t for x in ('score','rank','confidence','strength')): return 'SCR'
    if any(x in t for x in ('re.compile','re.search','re.fullmatch','digits','parse_reading','replace(')): return 'NUM'
    if any(x in t for x in ('crop','contour','box','localiz','region','polygon','detect')): return 'LOC'
    if any(x in t for x in ('recogniz','ocr','logits','tensor')): return 'REC'
    if any(x in t for x in ('exception','except','retry','fallback')): return 'FAL'
    if r in ('main.py','server_config.py') or 'format_response' in fn: return 'API'
    return 'VAL'

rules=[]; counts=Counter(); constants=[]; functions=[]; env=[]; regex=[]; imports=[]
for r,tree in trees.items():
    s=texts[r]; lines=s.splitlines(); parents={c:n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    def func(n):
        names=[]
        while n in parents:
            n=parents[n]
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)): names.append(n.name)
        return '.'.join(reversed(names)) or '<module>'
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom)): imports.append({'file':r,'line':n.lineno,'statement':ast.get_source_segment(s,n)})
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
            functions.append({'file':r,'function':func(n)+'.'+n.name,'start':n.lineno,'end':n.end_lineno,'status':status(r)})
        if isinstance(n,ast.Constant) and isinstance(n.value,(int,float)) and not isinstance(n.value,bool):
            constants.append({'file':r,'function':func(n),'line':n.lineno,'value':n.value,'context':lines[n.lineno-1].strip()})
        if isinstance(n,ast.Call):
            call=ast.unparse(n.func)
            if call.endswith(('getenv','environ.get')):
                env.append({'file':r,'function':func(n),'line':n.lineno,'expression':ast.get_source_segment(s,n)})
            if call.startswith('re.'):
                regex.append({'file':r,'function':func(n),'line':n.lineno,'expression':ast.get_source_segment(s,n)})
        # Exhaustive structural inventory, not a count of independently validated business rules.
        kind=None
        if isinstance(n,ast.If): kind='branch'; code=ast.unparse(n.test)
        elif isinstance(n,ast.IfExp): kind='conditional expression'; code=ast.unparse(n)
        elif isinstance(n,ast.ExceptHandler): kind='exception fallback'; code=ast.get_source_segment(s,n)
        elif isinstance(n,(ast.Return,ast.Raise,ast.Break,ast.Continue)): kind='exit'; code=ast.get_source_segment(s,n)
        elif isinstance(n,(ast.Assign,ast.AnnAssign,ast.AugAssign)):
            code=ast.get_source_segment(s,n) or ''
            if any(isinstance(x,ast.Constant) and isinstance(x.value,(int,float)) for x in ast.walk(n)) or any(isinstance(x,ast.Call) for x in ast.walk(n)): kind='assignment/operation'
        elif isinstance(n,(ast.For,ast.While)): kind='iteration'; code=ast.unparse(n.iter if isinstance(n,ast.For) else n.test)
        if not kind: continue
        # Never copy credential-related source into reports.
        if re.search(r'api_key|password|secret|authorization|bearer',code,re.I): code='[credential-related expression redacted]'
        fn=func(n); c=cat(r,fn,code); counts[c]+=1; rid=f'{c}-{counts[c]:05d}'
        ancestors=[]; a=n
        while a in parents:
            a=parents[a]
            if isinstance(a,ast.If): ancestors.append(ast.unparse(a.test))
        trigger='; nested under '.join(reversed(ancestors)) or 'On function/module execution; see caller'
        nums=[x.value for x in ast.walk(n) if isinstance(x,ast.Constant) and isinstance(x.value,(int,float)) and not isinstance(x.value,bool)]
        rules.append({'Rule ID':rid,'Category':c,'Rule name':fn+': '+kind,'Source file':r,'Function':fn,'Line numbers':f'{n.lineno}-{n.end_lineno}','Trigger':trigger,'Implementation':code,'Threshold':json.dumps(nums),'Input':'Referenced operands in implementation; enclosing function arguments','Output':'Assigned value / branch / return as shown','Dependencies':'; '.join(sorted({ast.unparse(x.func) for x in ast.walk(n) if isinstance(x,ast.Call)})),'Execution order':f'Source order {n.lineno}; enclosing control flow applies','Status':status(r),'Purpose':kind+'; exact source semantics retained','Reusability':'Review caller coupling before porting; see integration plan','Risk':'Static inventory item; no execution-based correctness guarantee','Evidence':f'{r}:{n.lineno}'})
with (OUT/'03_ALL_RULES_INVENTORY.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rules[0])); w.writeheader(); w.writerows(rules)
(OUT/'14_CONFIGURATION_AND_THRESHOLDS.json').write_text(json.dumps({'scope':'AST numeric literals, regex calls and environment expressions; includes tests/legacy; literals are not all thresholds','numeric_literals':constants,'environment_overrides':env,'regex_calls':regex,'parse_errors':errors},indent=2),encoding='utf-8')
(OUT/'function_index.json').write_text(json.dumps(functions,indent=2),encoding='utf-8')
(OUT/'import_index.json').write_text(json.dumps(imports,indent=2),encoding='utf-8')

models=[]
import onnx
for p in files:
    if p.suffix.lower() not in ('.onnx','.pth','.pt'): continue
    item={'path':rel(p),'bytes':p.stat().st_size,'sha256':digest(p),'status':status(rel(p))}
    if p.suffix=='.onnx':
        try:
            m=onnx.load(str(p),load_external_data=False)
            def info(v): return {'name':v.name,'dtype':v.type.tensor_type.elem_type,'shape':[d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]}
            item.update(inputs=[info(x) for x in m.graph.input],outputs=[info(x) for x in m.graph.output],opsets=[{'domain':o.domain,'version':o.version} for o in m.opset_import],producer=m.producer_name,producer_version=m.producer_version)
        except Exception as e: item['metadata_error']=str(e)
    else: item['metadata_note']='Not deserialized; tensor shapes/classes unknown unless companion config establishes them'
    models.append(item)
(OUT/'model_metadata.json').write_text(json.dumps(models,indent=2),encoding='utf-8')

def write(name,body): (OUT/name).write_text(body,encoding='utf-8')
def ref(r,fn):
    matches=[f for f in functions if f['file']==r and f['function'].split('.')[-1]==fn]
    return ', '.join(f"{r}:{f['start']}-{f['end']}" for f in matches) or r
def excerpt(r,fn):
    f=next((f for f in functions if f['file']==r and f['function'].split('.')[-1]==fn),None)
    if not f:return ''
    return '\n\n'+ref(r,fn)+'\n```python\n'+'\n'.join(texts[r].splitlines()[f['start']-1:f['end']])+'\n```\n'
scope='''\nAudit method: read-only static analysis of local workspace. No service startup, dependency changes, model downloads, inference or training. Default-enabled source paths are distinguished from optional callers; the live process environment and deployed command were not inspected. Full-text machine inspection is not equivalent to human semantic review. Structural inventory rows include operations, exits and nested branches, including test and backup code; they are not independent validated business rules. See coverage and function index for exact scope. No accuracy or latency claim is inferred from code alone.\n'''
write('01_PROJECT_ARCHITECTURE.md','# Local architecture\n'+scope+'''
`main.py` defines FastAPI and `uvicorn.run("main:app", reload=False)`; this is the available service entry point. Actual launch command is unknown. `RapidOCR()` initializes at import time. `/health`, `/analyze`, `/v2/analyze` are registered. Registry and adapter are in `analysis/engine.py`; there is no separate active registry.py or quality.py: quality is `analysis/pipeline.py:assess`.

Default `/analyze`: reliability.py → parsers/odometer.py → decimal_wheel.py; region and cropped recovery reuse RapidOCR recognition. V2: DashboardAnalyzer → semantic grouping/dashboard.py → validation.py. Optional detector initialized once from runs/odo_detector/weights/best.onnx; this detector is used by V2, not the default reliability path.

analysis/additional_recovery is opt-in recovery; visual pipeline is shadow-gated; experiments contain independent model evaluation/training; training contains dataset preparation and annotation services; benchmarks contain historical results and copied source; backups/checkpoint modules are snapshots, not automatically current logic. tests and local_batch_test are offline tools. The complete file manifest is in report 16; function/import indexes supply module detail.

No Git repository exists at the workspace root; status/history unavailable. No assumptions about GitHub were used.
'''+excerpt('main.py','run_best_pass')+excerpt('analysis/engine.py','get'))
write('02_COMPLETE_EXECUTION_FLOW.md','# Execution flow\n'+scope+'''
1. Import main: instantiate RapidOCR, parser map, gamma LUTs; initialize optional display detector; register DashboardAnalyzer.
2. resolve_image_or_url: JSON url/image_url/imageUrl or multipart file/url; reject malformed/missing/dual form sources. Fetch HTTP(S), 15-second timeout, 20 MiB cap. Decode BGR and resize.
3. /analyze: width 960; retain original if resized and ≤4 million pixels. Determine day/night at grayscale mean 75. read_dashboard performs cardinal trials, optional enhancement and deskew, region recognition, km-window and short-drum recovery, experimental selection if enabled, validation, cropped fallback, optional shadow diagnostics. Additional recovery runs only if enabled/shadow environment flag.
4. Normalize trip aliases; build status; collect candidateParameters BEFORE clearing target fields on redo. Return extractedData and diagnostic/timing/source fields.
5. /v2/analyze: validate registry type, width cap 4096, post-resize 24-million-pixel limit; threadpool invokes analyzer. Assess quality; base scale; orientation search; enhanced/high-resolution/detector/targeted/center recovery; analog deskew; map coordinates; group OCR; build semantic candidates; annotate display support; validate/refine; confirm and finalize; format_response.

Function-by-function source spans for every parsed Python file are in function_index.json. Exact conditional execution and dependencies are recorded per row in CSV and report 04. No static call graph can establish runtime branch frequency.
'''+excerpt('analysis/pipeline.py','analyze'))
write('04_ALL_RULES_DETAILED.md','# Detailed structural rule inventory\n'+scope+'\nEach entry preserves exact implementation and enclosing conditional context. Threshold lists on compound statements include descendant literals; consult line references to distinguish thresholds from dimensions/indices. Categorization is automatic and provisional. Else polarity, caller reachability and side effects require source context.\n'+''.join(f"\n## {x['Rule ID']} — {x['Rule name']}\n\nSource: {x['Evidence']}; span {x['Line numbers']}. Status: {x['Status']}.\n\nTrigger context: `{x['Trigger']}`\n\n```python\n{x['Implementation']}\n```\n\nNumeric literals: {x['Threshold']}. Dependencies: {x['Dependencies']}. Execution: {x['Execution order']}. Input/output: {x['Input']}; {x['Output']}. Reuse/risk: {x['Reusability']}; {x['Risk']}.\n" for x in rules))
write('05_IMAGE_PREPROCESSING_AND_ALIGNMENT.md','# Preprocessing and alignment\n'+scope+'''
Main decode uses OpenCV IMREAD_COLOR, then width-only aspect-preserving INTER_AREA resize; no explicit Pillow EXIF transpose. OpenCV decoder orientation behavior depends on installed build and embedded metadata; explicit EXIF correction cannot be claimed. No universal minimum resolution gate exists at decoding.

Day/night gamma LUTs are 1.6/0.58; mean gray <75 selects night. Enhancement: LAB L-channel CLAHE 8×8, clip 2.5 day /3 night; Gaussian sigma 2; unsharp weights 1.45,-0.45. These produce conditional additional candidates, not unconditional replacements of the original input.

Default cardinal rotation ordering is original, clockwise 90, counterclockwise 90, 180; early success can stop search. Weak reading triggers chosen-orientation enhancement, then center 15–85% crop, estimated fine deskew and 1.75× analog enhancement. Angle estimation uses inner 20–80%, CLAHE 2.5/4×4, 25×7 blackhat, Otsu, external contours, minAreaRect; area ≥1.5%, aspect 2.2–7.5, absolute angle ≤40; largest eligible area wins. rotate_bound skips |angle|<0.5; otherwise cubic affine with replicated borders and enlarged canvas.

V2 analog helper additionally tries estimated angle if |angle|≥2, zero and ±25/±12, deduplicated within 4 degrees; at most six attempts. Rank is (has odometer, upright dial anchor score, confidence); early exit requires anchor≥1 and confidence≥.92. This helper differs from default reliability deskew and is not evidence that default runs all fallback angles.

Perspective rectification exists in reliability.rectify_candidate, cropped_odometer.crop_region and decimal_wheel._extract_wheel_core. It depends on an OCR quadrilateral; it cannot recover a missed display by itself. Hough transforms, explicit model-based global orientation classification and universal perspective accuracy are not established by the reviewed default path.
'''+excerpt('analog_deskew.py','estimate_drum_tilt_angle')+excerpt('analysis/reliability.py','rectify_candidate')+excerpt('analysis/cropped_odometer.py','recognize_variants'))
write('06_ODOMETER_LOCALIZATION.md','# Localization\n'+scope+'''
Default localization starts with RapidOCR text polygons and semantic numeric eligibility, not a YOLO odometer proposal. Labels, distance units, dial tick context, position, digit count and decimal evidence separate readings from clock/speed/trip. It is heuristic and can fail on coincidental valid numbers. Region trials add padded/rectified OCR crops and recognition-only calls; native-resolution recovery is conditional on retained source.

V2 optional display detector letterboxes to 640×640 filled with 114, scale 1/255 RGB; output must be [1,5,N]. Detection threshold .35; reject nonfinite values and boxes <8×5; NMS .45; retain top three, recognize at most two display crops. Crop padding 12% horizontal,25% vertical; scaling ≤3 and long side≤960. Display annotation requires ≥.8 OCR box area overlap. Detector confidence supports a candidate, never proves odometer identity. An analog fallback uses top display with 15% padding or center 15–85%.

Track transform provenance through rotation, crop, padding, perspective and resize; source and local coordinates must not be mixed. Candidate regions are capped at two. No separate learned dashboard/instrument cluster classifier was established in the default route.
'''+excerpt('analysis/detector.py','decode')+excerpt('analysis/reliability.py','windows')+excerpt('analysis/pipeline.py','candidate_regions'))
write('07_MECHANICAL_AND_DIGITAL_RULES.md','# Mechanical and digital rules\n'+scope+'''
Mechanical default logic recognizes a full number with RapidOCR, then analyzes the last wheel for decimal placement. It rectifies the wheel core; compares shared-threshold polarity, bright fraction, LAB chroma, background/quantile shifts, ink height/center, adjacent wheel steps and explicit tenths cue. It distinguishes decimal / whole / ambiguous; ambiguous scale caps confidence and causes redo in the API. This is not a generic transitional-digit decoder.

VisionState wheels-v3 is a supporting opt-in wheel-state model: 5–6 mechanically eligible digits, up to three cached calls; cell tensor grayscale via channel minimum, bilinear 32×48, context 64×48, 1% autocontrast, /255. CPU session 2 intra/1 inter threads; artifact hash checked; 100 phase positions via argmax/10, round nearest integer modulo ten. Probabilities are also summed into digit identities, margins and alternatives. This constitutes fractional wheel-state handling in optional code; no carry-aware temporal reconstruction can be inferred. wheels-v1/v2 are experimental artifacts.

Digital default recognition also uses RapidOCR. Labels ODO/TOTAL/TRIP, unit evidence and exclusion regexes distinguish readings. There is no default dedicated LCD/LED or per-color recognition model established. Additional digital recovery and display classification are opt-in; image variants and seven-segment/template reconstruction in visual/adaptive modules must not be advertised as unconditional production logic. Unknown/ambiguous observations are retained for review or rejected rather than assigned a supported color/segment capability.
'''+excerpt('analysis/decimal_wheel.py','analyze_decimal_wheel')+excerpt('analysis/supporting_wheels.py','supporting_wheels')+excerpt('analysis/additional_recovery/display_type.py','classify_odometer_display'))
write('08_OCR_MODELS_AND_ENGINES.md','# Model inventory\n'+scope+'''
RapidOCR is initialized once without constructor overrides, with use_cls=False at main.run_ocr; recognition confidence is rounded to three decimals. requirements.txt pins rapidocr 3.10.1 and onnxruntime 1.32.0; pins alone do not prove installed versions. Direct recognize_txt is used for batches of cropped candidates. V2 adapter serializes full OCR calls with a lock. Failure to initialize the global RapidOCR object is not caught in main.

The complete local artifact inventory, exact byte sizes, hashes and ONNX graph tensor shapes/opsets are in model_metadata.json, including models inside the existing environment. No checkpoint was executed/deserialized. Architecture/model version cannot be proved solely by filenames. Detector source calls its wrapper YOLO11; YOLO26n is supplied new-pipeline context, not the current local detector identity. OpenOCR ONNX, final_crnn.pth and VisionState v1/v2/v3 are present in experiments. Exact character dictionaries, normalization and execution provider must come from each caller/config; unknown metadata is not fabricated. No Tesseract/EasyOCR runtime use is established in the reviewed API paths. Paddle/PP-OCR identity must be checked against the bundled RapidOCR configuration and model metadata rather than inferred from library capability.
\n'''+ '\n'.join(f"- `{m['path']}` — {m['bytes']} bytes; graph inputs `{m.get('inputs','unknown')}`; outputs `{m.get('outputs','unknown')}`." for m in models)+excerpt('analysis/supporting_wheels.py','wheel_session'))
write('09_CANDIDATE_SCORING_AND_VALIDATION.md','# Candidate scores and validation\n'+scope+'''
Default parser rejects trip-box readings as odometer; explicit ODO wins eligibility; non-mechanical decimal candidates are excluded. Unlabelled dial readings below km/h or small lower dashboard readings are excluded; ≥4 digits, or ≥3 with label/unit, required. Lexicographic semantic rank: inline ODO, unit, analog tenths, not noisy, not overflow, then label affinity +.25 for 5–6 digits +.1 OCR confidence. Label affinity is reciprocal of normalized horizontal/vertical distance, within max(250,10×label height). It is not largest-number selection.

Trial strength and choose are reproduced below exactly. Adaptive and full share a support group; repeated orientations do not become independent families. Final evidence confidence is the minimum of parser score, OCR, display, selection, completeness, decimal placement and consistency. Levels high≥.90, medium≥.70. Parser force-low ceiling .65; overflow ceiling .85. Region recovery can cap at .65 or .79. These are heuristic scores, not calibrated correctness probabilities.

V2 initial score = clamp(.40 recognition + .15 min(passes,3) + .20 labelled + .08 unit −.15 conflict,0,.99). Distance evidence = clamp(.30 mean OCR +.25 min(count/3,1)+.15 agreement+.08 display+.10 labelled+.02 unit+.05 alignment−.20 conflict,0,.99). Alignment compares whole OCR-box axes within 15°, not digits. Later refinement can change scores (including analog promotion ≥.92 and decimal ceilings), so the initial formula is not the final returned confidence. Full refinement and finalization are reproduced below. Different displays and unresolved conflicts can prevent confirmation despite high OCR.

No global letter-to-digit O/I/S/B/Z/G substitution is established in default numeric parsing. O/0 and I/1/L variants appear in label regexes. Commas are removed; numeric float parsing loses leading zeros; decimals may be visually reconstructed for mechanical wheels. Units km/mi are identified without distance conversion. Default parser defaults unit to km; dashboard.parse_reading preserves absent unit as None: conflicting policy across endpoints.
'''+excerpt('analysis/reliability.py','strength')+excerpt('analysis/reliability.py','choose')+excerpt('analysis/reliability.py','validate')+excerpt('analysis/validation.py','refine_candidates')+excerpt('analysis/validation.py','confirm')+excerpt('analysis/validation.py','finalize')+excerpt('analysis/validation.py','format_response'))
write('10_FALLBACK_AND_RETRY_FLOW.md','# Fallback and retry\n'+scope+'''
Default order: up to four full cardinal OCR → chosen orientation adaptive enhancement if level not high or strength<1.4 → one center estimated deskew if still not high or strength<1.3 → choose → region trials, km-window recovery, short-drum retry if not high / strength<1.5 / analog tenths / clipped / short / conflicting → optional experimental selection and targeted recovery (caught errors preserve baseline) → evidence validate → cropped recovery if no value, low or confidence<.70 → shadow diagnostics if enabled → return.

Initial full/enhanced/deskew work is 1–6 full OCR calls before region work; actual typical counts require logs. Recognition-only batches contain multiple images and must not be counted as one OCR image. V2 orientation 1–4 + enhancement1 + high-resolution≤2 + detector crops≤4 + targeted≤2 + center≤1 + analog≤6 gives a structural upper bound of 20 OCR calls, excluding internal library retries; sufficient() and analog checks reduce work. No global default inference timeout/retry budget is established.

Optional additional recovery defaults: 2.8-second cooperative budget,18 OCR images, routing quotas; individual blocking inference may exceed time budget. Model/load/inference exceptions have path-specific handling: optional detector failures are caught; global RapidOCR init and ordinary run_ocr exceptions are not universally caught and can surface as server errors. There is no demonstrated GPU-to-CPU exception retry in main; VisionState explicitly requests CPU.

Cropped recovery needs detection≥.80, recognition≥.85 and≥2 agreeing variants; conflicting alternative≥.90 rejects. Final cropped confidence≤.89. Failure returns None to baseline. No recursive unlimited retry is evident in reviewed path.
'''+excerpt('analysis/cropped_odometer.py','agreed_numeric_reading')+excerpt('analysis/additional_recovery/dispatcher.py','run_additional_recovery'))
write('11_PERFORMANCE_ANALYSIS.md','# Performance\n'+scope+'''
RapidOCR and detector initialized once; V2 uses recognition lock; detector DNN lock; wheels session lru_cache(1), hash-verified, CPU thread limits and request crop cache, max3 calls. Full/adaptive evidence grouping prevents multiplying independent support. Conditional enhancement and sufficient() bound work. Direct recognition batches avoid rerunning text detection on each polygon crop. Width caps and original-resolution retention are path-specific. /v2 threadpool moves processing out of async handler; default /analyze invokes synchronous OCR from its async function, with no equivalent threadpool around run_best_pass.

Fetch timeout15 seconds is not an end-to-end OCR timeout. Additional recovery's2.8-second deadline is cooperative. Quality assesses Laplacian variance and pixel fractions≥250/≤10; report-only metrics are not universal rejection gates. Numerous flush=True diagnostics may add overhead when enabled; diagnostics module controls printing.

YOLO/OpenOCR can avoid repeat full-image text detection: propose display crops once per tested orientation, then recognize bounded corrected variants. Preserve native pixels and batch crops; cache crop hashes and reuse sessions. Benchmark detection, rectification, recognition and validation separately; no speedup factor can be claimed from static review. Existing benchmark reports are historical, not fresh execution results.
'''+excerpt('analysis/pipeline.py','assess')+excerpt('analysis/diagnostics.py','diagnostic_print'))
integration='''
Recommended proposal, not implemented: image decode/native source → bounded cardinal orientation proposals → YOLO26n candidate boxes with invertible source transforms → padded crop and geometry-based rectification → OpenOCR raw/enhanced crops → existing semantic exclusions/ODO-TRIP/unit association → candidate grouping with family-aware agreement → mechanical decimal verification and optional validated wheel model → conflict/completeness confidence ceilings → existing endpoint serializer. Keep both existing API policies explicit; use a backend adapter only after confirming Java contract. Avoid selecting orientation or identity by detector score alone.

Evaluate detector threshold/box padding with recognition exact-match and false-accept rate, including upside-down displays, speed ticks, clocks, trip and undecodable images. Hold out visual-correlated groups, not only filenames. Calibrate confidence on a held-out labeled set. Add shadow comparison before any accepted-reading replacement. Preserve diagnostic candidates separately from accepted values.

YOLO26n-OBB necessity is unproven. Existing minAreaRect, affine and quadrilateral perspective correction can address tilted text when a usable candidate exists. Axis-aligned boxes need padding to avoid cutting tilted digits; OBB may help tight angled localization but does not solve 180° ambiguity, semantic identity or missed detection by itself. Run a controlled AABB+rectification versus OBB experiment on the same difficult images before deciding. No replacement of the working path is justified solely by supplied detector mAP.
'''
write('12_YOLO_OPENOCR_INTEGRATION_PLAN.md','# Integration proposal\n'+scope+integration+'\nEvidence: '+ref('analysis/reliability.py','rectify_candidate')+'; '+ref('analysis/validation.py','confirm')+'; '+ref('analysis/supporting_wheels.py','supporting_wheels'))
write('13_EXISTING_VS_NEW_PIPELINE.md','# Existing versus proposed\n'+scope+'''
Supplied experimental context only: YOLO26n validation mAP50 97.60%, independent mAP50 98.20%, mAP50–95 57.07%; custom878 images; initial20-image detection50%, cardinal rotations60%,5 low-confidence detections,3 undetected; fine angles sometimes wrong regions; detector-high sometimes upside down/speed ticks; OpenOCR fine-tuning separate. These figures were not independently reproduced and are not evidence of current local OCR accuracy. The denominator/overlap for the five low-confidence detections needs clarification.

| Concern | Existing implementation evidence | Proposed transfer |
|---|---|---|
| Orientation | Cardinal text passes, semantic labels and dial landmarks | Rank recognized upright content, retain rival orientations |
| Localization | OCR polygons and optional V2 display detector | YOLO proposals plus semantic validation |
| Tight rotated crop | Affine/perspective rectification | Preserve crop padding and transforms |
| Mechanical | Decimal-wheel visual evidence; optional phase model | Verify wheel scale after OpenOCR |
| Digital | Label/unit/exclusion and variant agreement | Reuse semantics; validate on digital holdout |
| Confidence | Heuristic evidence, conflicts, ceilings | Calibrate on labeled outcomes |
| Failure | Null/redo and separate tentative candidates | Preserve rejection and review policy |
| CPU | Cached sessions, bounded branches and batches | Compare end-to-end latency, not detector time only |
'''+integration)
summary={'files_enumerated':len(files),'text_files_machine_inspected':len(texts),'python_files_ast_inspected':len(trees),'structural_inventory_rows':len(rules),'categories':dict(sorted(counts.items())),'statuses':dict(Counter(x['Status'] for x in rules)),'parse_errors':errors}
(OUT/'audit_counts.json').write_text(json.dumps(summary,indent=2))
write('15_FINAL_AUDIT_SUMMARY.md','# Audit findings\n'+scope+'\n```json\n'+json.dumps(summary,indent=2)+'\n```\n'+'''
Most reusable components are source-coordinate provenance, cardinal orientation trials with semantic evidence, perspective crop rectification, ODO/TRIP/clock/speed exclusions, mechanical decimal-wheel analysis, family-aware agreement and conflict/review ceilings. Default RapidOCR is responsible for recognition in available API source; successful-image attribution needs labeled traces and cannot be inferred from model presence.

Material API finding: neither endpoint directly implements {imageUrl,odometer,confidenceLevel,satisfied}. Default returns extractedData.odometer plus status/redoRequired; V2 uses its own formatter. Confidence is a 0–1 heuristic decimal; no satisfied field is established. Java compatibility cannot be verified without Java DTO/controller/adapter source. candidateParameters can retain a tentative value after extractedData is cleared; clients must obey status/review policy. /analyze high-confidence trip data can yield success without an accepted odometer; success must not be mapped blindly to satisfied=true.

Duplicate/conflicting policies: .90/.70 levels repeat across parser/validation/pipeline; default unit km versus V2 unknown; default family-based ranking versus V2 pass-based scoring; multiple rectification implementations with differing padding/provenance; backup versions must not be combined with current rules. main.make_center_dial_zoom and run_ocr parser-generic paths need caller-specific reachability review; no whole-program dead-code proof is claimed. Checkpoint/snapshot status is provisional when not imported.

Limitations: no Git metadata; no live environment/launch verification; no new inference/tests/latency runs; automated exhaustive indexing does not establish semantic review of every experimental/backup branch. Third-party internals are not fully audited. No claim of completeness of independently reviewed behavioral rules is made. Exact typical pass counts, model-by-image responsibility and installed runtime providers require controlled runtime traces. No production changes were implemented.
'''+integration)
write('16_AUDIT_COVERAGE.md','# Coverage and integrity\n'+scope+'\nEvery file found is listed below. Text files were read in full by the audit extractor; AST inspection indexed branches, exits, loops, numeric operations, imports, regexes and environment lookups for parsed Python. Semantic findings are limited to cited paths; backups/experiments were structurally inspected, not exhaustively interpreted. Binary content was not treated as source.\n\n| File | Bytes | Inspection / skip reason |\n|---|---:|---|\n'+'\n'.join(f'| `{r}` | {size} | {reason} |' for r,size,reason in coverage))
changed=[r for r,h in baseline.items() if not (ROOT/r).is_file() or digest(ROOT/r)!=h]
original_paths=set(files)
new=[rel(p) for p in ROOT.rglob('*') if p.is_file() and OUT not in p.parents and p not in original_paths]
verification={'initial_git':initial_git,'final_git':git(),'changed_or_missing_existing_files':changed,'new_files_outside_audit':new,'rule_ids_unique':len({x['Rule ID'] for x in rules})==len(rules),'source_locations_valid':all(1<=int(x['Line numbers'].split('-')[0])<=len(texts[x['Source file']].splitlines()) for x in rules),'source_sha256_verification':'all non-venv/non-bytecode pre-existing files hashed before and after','counts':summary}
(OUT/'verification.json').write_text(json.dumps(verification,indent=2))
with (OUT/'16_AUDIT_COVERAGE.md').open('a',encoding='utf-8') as f:f.write('\n\nVerification:\n```json\n'+json.dumps({k:v for k,v in verification.items() if k!='counts'},indent=2)+'\n```\n')
print(json.dumps(summary)); print('Integrity changed:',len(changed),'new outside:',len(new),'models:',len(models))
