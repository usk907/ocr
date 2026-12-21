import ast, json, hashlib, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'OCR_IMPLEMENTATION_AUDIT'
def append(name,s):
    with (OUT/name).open('a',encoding='utf-8') as f:f.write('\n\n'+s+'\n')
cfg=ROOT/'.venv/Lib/site-packages/rapidocr/config.yaml'
selected=[cfg,ROOT/'.venv/Lib/site-packages/rapidocr/default_models.yaml']+list((ROOT/'.venv/Lib/site-packages/rapidocr/ch_ppocr_rec').glob('*.py'))+list((ROOT/'.venv/Lib/site-packages/rapidocr/inference_engine/onnxruntime').glob('*.py'))
deps=[]
for p in selected:
    s=p.read_text(encoding='utf-8-sig'); deps.append({'path':p.relative_to(ROOT).as_posix(),'lines':len(s.splitlines()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(OUT/'selected_dependency_coverage.json').write_text(json.dumps(deps,indent=2))
append('08_OCR_MODELS_AND_ENGINES.md','''## Installed engine evidence

Selected dependency sources were additionally inspected (selected_dependency_coverage.json). Installed dist-info directories match rapidocr3.10.1, onnxruntime1.32.0, opencv-python5.1.0.95, numpy2.5.5, fastapi0.166.0, uvicorn0.56.0.

`.venv/Lib/site-packages/rapidocr/config.yaml`: Det and Rec select PP-OCRv6 small, ch, ONNX Runtime; bundled artifacts PP-OCRv6_det_small.onnx and PP-OCRv6_rec_small.onnx. Cls selects mobile PP-OCRv4; bundled artifact ch_ppocr_mobile_v2.0_cls_mobile.onnx, labels0/180, threshold.9, shape[3,48,192], batch6. main.run_ocr explicitly disables cls, so classifier availability is not evidence of invocation there.

Global text_score .5; preprocess min/max side30/2000; vertical padding true, min_height30,width_height_ratio8. Detector min-side target736; mean/std .5 each; DB thresh.3,box_thresh.5,max_candidates1000,unclip1.6,dilation true,fast score mode. Recognition shape[3,48,320], batch6; width adapts to aspect ratio. ch_ppocr_rec/main.py:160-183 resizes to48 high, transposes CHW,/255,subtract.5,divide.5,zero right padding. Recognition dictionary comes from ONNX metadata (`get_character_dict`, inference_engine/onnxruntime/main.py:get_character_list); decoder adds blank and space. ch_ppocr_rec/utils.py:95-121 removes repeated tokens and ignored blank, averages retained token confidences (zero if empty), rounds5 decimals; main rounds3 before downstream heuristics.

ONNX provider_config.py:20-54 starts with CPUExecutionProvider and prepends explicitly enabled accelerators if available. Installed config disables CUDA/DML/CANN/CoreML; CPU is the expected default, not proof of a running session's providers. This corrects any impression that no library-level provider fallback exists: unavailable requested accelerators have source-level availability fallback, distinct from retrying a failed inference.

Experimental evaluate.py:70-145: OpenOCR CPU2/1 threads, aspect-preserving padded CHW /127.5−1 input, dictionary openocr_dict.txt plus blank/space, CTC greedy duplicate/blank collapse with class-count check. LCD CRNN CPU, RGB256×64,/127.5−1,12 classes:0123456789.,blank11. final_crnn.pth is loaded weights_only=True by evaluation source; audit did not load it. wheels-v1/v2/v3 CPU evaluation produces fractional states and nearest-digit rounding; only v3 has a service-support caller.
''')
append('05_IMAGE_PREPROCESSING_AND_ALIGNMENT.md','''## Additional reviewed rules

reliability.py:333-543 bounds region proposals to3, each raw+CLAHE2.0/6×2, with Otsu if gray std<35 and Gaussian adaptive threshold block21,C5 for short/clipped/review candidates. Thus this batch has≤12 crop images. Non-dial picked polygons at12–45° and4–6 digits get perspective crops with padding(0,0),(.25,.05),(.40,.05). Mechanical boundary recovery uses(0,.20),(−.12,.20),(−.17,.25); other aspect/short conditions select alternate padding. See exact CSV/source branches.

additional_recovery/digital_recovery.py:28-63 (opt-in): normalize spaced thousands, clipped k/km suffix, permit3-digit only with ODO/TOTAL. Upscale height<120 by≤3 toward260 high; Gaussian background sigma=max(5,min dimension×.18), divide by max(background,12),×128, CLAHE2.8/6×2, and inverse variant. mechanical_recovery.py:21-51 (opt-in): remove whitespace; optional leading U/O/0 correction to0 for five following digits; slash token extraction;5–7 digits with optional km; raw,CLAHE2.5/6×2,illumination normalization sigma=max(5,min dimension×.25),denominator≥14,×120,median3 CLAHE variants. These scoped substitutions must not be generalized to all OCR text.

digit_segmentation.py:8-81 (optional visual verification): CLAHE2/4×4,Gaussian3×3,Otsu plus inverse; normalize foreground glyph with aspect preservation to32×48 with six pixels reserved, nearest interpolation; reject width<2 or height<3. visual_verification.py:25-28 provisional similarity .72,margin.08,display.78,max24 segmentation evaluations. Adaptive layout uses Sobel/connected components; its presence is not unconditional production segmentation.
''')
append('09_CANDIDATE_SCORING_AND_VALIDATION.md','''## Opt-in replacement policy

analysis/additional_recovery/candidate_verification.py:6-202 aggregates by(value,orientation,decimal_status), sums agreement and retains max confidences/landmarks. Score tuple first component=OCR+.35 explicit+.25 landmark>1+.15 min(3,agreement)+.20 length≥5+.15 length6+.22 decimal+.12 whole−.40 ambiguous−.30 negative landmark; tie agreement,then confidence. Verified pool requires≥2 reads and OCR≥.80,or explicit ODO and OCR≥.88. Replacement requires a prefix/tick-unmerge/decimal-scale/orientation/digit-repair gate. Ambiguous mechanical decimal rejects. No verified candidate may clear known clock/upside-down-short baseline. Same numerical value retains baseline. A duplicated conditional returns keep_baseline on both sides of orig_val check (redundant expression).

dispatcher.py:_build_recovered_extracted caps recovery at.88 unless≥3 agreeing reads,OCR≥.92,decimal confidence absent or≥.92,and unambiguous; corroborated case caps.95. A short explicit≤3-digit candidate cannot be promoted by this path. These rules run only with additional recovery enabled; shadow records do not apply replacements.
''')
append('11_PERFORMANCE_ANALYSIS.md','''## Historical evidence, not fresh validation

benchmarks/additional_recovery_v1/baseline_summary.md:1-12 records31 images,31 completed requests,19 success,12 redo,17 non-null odometers,14 null; mean2.135s,max3.237s. Success count differs from odometer-present count. Ground truth correctness is not established by these counters. benchmarks/visual_integration_audit/audit_summary.md:1-15 records104 historical tests passed and restricted old shadow wiring; current reliability.py contains expanded provenance/shadow pooling, so that older connectivity description must not override current source. Diagnostics always attempts writing and catches UnicodeEncodeError; it has no enable flag (analysis/diagnostics.py:8-31).
''')
repos=[]
for r in ['experiments/OdoOCR','training/external_datasets/Odometer_Detection']:
    def run(args):
        p=subprocess.run(['git','-C',str(ROOT/r)]+args,capture_output=True,text=True);return {'exit_code':p.returncode,'output':p.stdout.strip(),'error':p.stderr.strip()}
    repos.append({'path':r,'status':run(['status','--porcelain=v1']),'history':run(['log','-5','--format=%h %s'])})
(OUT/'nested_git_evidence.json').write_text(json.dumps(repos,indent=2))
append('01_PROJECT_ARCHITECTURE.md','Nested Git repositories exist at experiments/OdoOCR and training/external_datasets/Odometer_Detection. Both status outputs were clean at first and subsequent inspection; their last five commit subjects/hashes are in nested_git_evidence.json. This does not supply history for root production source. No remotes/credentials were reported.')
append('16_AUDIT_COVERAGE.md','Selected dependency coverage: selected_dependency_coverage.json. Nested Git status/history: nested_git_evidence.json. Root Git remains unavailable. JSONL logs were enumerated/hashed but not fully parsed by the initial extractor; historical Markdown summaries were reviewed. Source-level coverage is structural, not an assurance of complete behavioral interpretation.')
append('15_FINAL_AUDIT_SUMMARY.md','Installed default OCR models are PP-OCRv6 small detection/recognition; bundled0/180 classifier is disabled in main OCR calls. Both nested repositories are clean; neither versions the root implementation. See reports05/08/09/11 supplements for detailed dependency, optional recovery and historical evidence. Remaining manual semantic review is explicitly disclosed; structural counts must not be presented as independently verified production business-rule totals.')
print('Supplemented reports and selected dependency/nested Git evidence.')
