import sys,json,csv,hashlib,statistics,contextlib,io,time,importlib.metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate as e
import numpy as np
import onnxruntime as ort
OUT=e.OUT;ROOT=e.ROOT
def md(name,text):(OUT/name).write_text(text,encoding='utf8')
models=['wheels-v1','wheels-v2','wheels-v3','lcd','openocr']
data={m:json.loads((OUT/(m+'_results.json')).read_text()) for m in models}
manifest=json.loads((OUT/'evaluation_manifest.json').read_text())
allresults=[r for j in data.values() for r in j['results']]
e.write_csv('mechanical_recognition_results.csv',[r for r in allresults if r['model'].startswith('wheels')])
e.write_csv('digital_recognition_results.csv',[r for r in allresults if r['model'] in ('lcd','openocr')])
hashes=[]
for p in ROOT.iterdir():
 if p.suffix in ('.onnx','.pth','.json','.txt'):
  hashes.append({'file':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
e.write_csv('download_manifest.csv',hashes)
source=['main.py']+[str(p) for p in Path('analysis').glob('*.py')]
e.write_csv('production_source_hashes.csv',[{'file':p,'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in source])
comparison=[]
for m,j in data.items():
 r=j['results'];p=j['performance'];file=ROOT/(m+'.onnx' if m.startswith('wheels') else 'final_crnn.pth' if m=='lcd' else 'openocr_rec_model.onnx')
 comparison.append({'model':m,'state':'downloaded_and_executed','bytes':file.stat().st_size,'windows':len(r),
 'unique_images':len({a['path'] for a in r}),'reference_raw_digit_matches':sum(a['raw_digit_proxy_match'] for a in r),
 'reference_status':'provisional; candidate windows may be clipped or unrelated',**p})
for m,reason in [('meter-ocr','no repository license found; TFLite runtime absent'),('Odometer_Reading_Extraction','weights license unclear; Drive endpoint returned HTML; legacy Keras dependencies absent')]:
 comparison.append({'model':m,'state':'investigated_excluded','reason':reason})
e.write_csv('model_comparison.csv',comparison)
availability=[
dict(name='VisionState wheels v1/v2/v3',url='https://huggingface.co/oleost/visionstate-wheel-reader',architecture='wheel-position neural classifier; v2/v3 cell+context ensemble-distilled branch model; exact layer topology not established',task='mechanical wheels, 100 angular positions',weights='all 3 ONNX downloaded and executed',code_license='Apache-2.0 upstream VisionState; separate application code not imported',weights_license='Apache-2.0 model card and model repository LICENSE',commercial='permissive stated license with attribution/notice obligations',size='2264691 / 6102872 / 6102872 bytes',dependencies='existing onnxruntime numpy Pillow OpenCV',input='N,1,48,32 grayscale darkest channel autocontrast 1%; v2/v3 context N,1,48,64',output='N,100 position logits or log probabilities; v2/v3 also embedding',cpu='measured two threads',onnx='native',display='mechanical',localization='digit boxes required',published='water/gas meter datasets; wheel-v2 reported 94% six-wheel Word-Wheel test; not vehicle validation'),
dict(name='OICWS LCD',url='https://github.com/OICWS/lcd-digit-recognition',architecture='YOLOv8n detector plus CNN 2-layer bidirectional LSTM CTC recognizer',task='industrial LCD sequence',weights='CRNN downloaded/executed; detector available but not executed',code_license='AGPL-3.0',weights_license='CC BY 4.0 according to README',commercial='attribution for weights; code copyleft conditions require review before integration',size='CRNN 14483509; detector advertised 6242474 bytes',dependencies='existing torch numpy Pillow; minimal inspected CRNN class; no ultralytics installed',input='RGB 3,64,256 normalized [-1,1]',output='CTC sequence digits and decimal, 12 classes incl blank',cpu='measured two threads',onnx='no supplied ONNX found; export not tested',display='seven-segment digital',localization='external LCD crop or YOLO detector',published='100% val/98% real-world claimed; 800 to 1400 internal photos, unreleased; adjacent repeats limitation'),
dict(name='Odometer Reading Extraction',url='https://github.com/chamandeep617/Odometer_Reading_Extraction',architecture='legacy Keras Faster R-CNN',task='detect digit objects; odometer extraction unfinished per README',weights='Drive link resolves to HTML confirmation; checkpoint usability and size unverified',code_license='Apache-2.0 file under cvision_project',weights_license='not independently specified',commercial='exclude production recommendation pending explicit weight terms',size='unverified external checkpoint; not downloaded',dependencies='legacy Keras/TensorFlow; absent',input='variable detector image; exact normalization unverified',output='digit boxes; full odometer extraction not finished',cpu='possible framework support untested',onnx='not provided',display='seven-segment vehicle odometer',localization='detector proposes digits; KM heuristic proposed',published='no quantitative evaluated results found in inspected README'),
dict(name='Meter-OCR',url='https://github.com/Suikyoo/meter-ocr',architecture='small Conv2D/Dense int8 CNN',task='fixed-camera LCD/LED digit classification',weights='TFLite file HTTP 200; embedded model_data.cc present; not downloaded/executed',code_license='no LICENSE file in recursive repository listing',weights_license='no explicit weights grant found',commercial='exclude production recommendation until license clarified',size='README approx 40 KB; exact transfer not measured',dependencies='TensorFlow Lite Micro firmware; TensorFlow training, Python 3.12',input='20x32 contrast-stretched grayscale',output='0-9 blank unsure, 12 classes',cpu='embedded CPU documented, local runtime absent',onnx='no native export found',display='digital seven-segment',localization='manual per-install digit boxes/anchor; server zone suggestions',published='training script reports metrics; no transferable accuracy benchmark established'),
dict(name='OpenOCR mobile RepSVTR',url='https://github.com/Topdu/OpenOCR/releases/tag/develop0.0.1',architecture='SVTRv2_mobile RepSVTR encoder CTC decoder',task='general scene-text sequence',weights='mobile recognizer ONNX downloaded/executed; detector available',code_license='Apache-2.0',weights_license='no separate explicit grant established for release ONNX',commercial='hold production recommendation pending weights license confirmation',size='recognizer 25138527; detector listed 12420719 bytes',dependencies='existing onnxruntime numpy OpenCV plus dictionary',input='3x48 width padded to >=320 with aspect resize, normalized [-1,1]',output='CTC character classes using ppocr dictionary plus blank/space',cpu='measured two threads',onnx='native',display='general text; tested mechanical and digital',localization='external text crop; detector not evaluated',published='general OCR benchmark; no odometer benchmark established')
]
e.write_csv('model_availability.csv',availability)
links='\n'.join('- ['+r['name']+']('+r['url']+')' for r in availability)
md('license_review.md','# License review\n\n'
'VisionState is the clearest candidate for continued mechanical experiments. Its model card and downloaded LICENSE state Apache-2.0. '
'OICWS distinguishes AGPL-3.0 code from CC BY 4.0 weights. The isolated test compiled only the inspected network class with installed PyTorch, without importing its detection stack. '
'Any future code redistribution or service integration needs the applicable notices and licensing review. '
'OpenOCR code is Apache-2.0 but a separate release-weight license was not established. The legacy odometer checkpoint and Meter-OCR lack sufficiently clear weight terms for production recommendations.\n\n'
'Repository snapshots and downloaded license texts are preserved under experiments/specialized_ocr/research. These findings identify repository declarations and unresolved grants.\n\n'+links+'\n')
lines=[]
for m,j in data.items():
 p=j['performance'];lines.append(f"| {m} | {p['init_seconds']*1000:.1f} | {p['inference_ms_mean']:.2f} | {p['inference_ms_max']:.2f} | {p['peak_bytes']/2**20:.1f} |")
md('performance_report.md','# CPU performance\n\nEach model ran in its own process with two intra-op threads and one inter-op thread. Timing includes cold first inference among window samples. Full display times include preprocessing in the CSVs.\n\n| Model | Initialization ms | Mean inference ms/window | Max ms/window | Peak process MiB |\n|---|---:|---:|---:|---:|\n'+'\n'.join(lines)+'\n\nThe wheel models batch all visible cells in one call. Per-digit observations retain batch evidence, not a claim of independently measured single-cell latency. A separate single-cell probe is recorded below when available. No packages were installed. These local experiments do not establish performance in AWS with two vCPUs and 1 GB RAM.\n')
md('memory_report.md','# Memory measurements\n\nWindows GetProcessMemoryInfo PeakWorkingSetSize was read in each isolated model process after inference. '
'The peak includes Python, OpenCV and all imported comparison modules. It excludes the full RapidOCR service and concurrent requests. '
'Peak measurements are in model_comparison.csv and performance_report.md. Adding a model to the 497 MiB baseline cannot be estimated by adding independent process peaks.\n')
od=[r for r in e.rows(OUT/'per_digit_comparison.csv') if 'od51' in r['path'] and 'rotated_90_cw/localized' in r['window'].replace('\\','/')]
md('od51_model_comparison.md','# od51 physical wheel comparison\n\n'
'The complete clockwise saved crop was segmented using panel geometry and the saved OCR digit count. The expected digits were used only after inference for comparison. All three wheel models and OpenOCR produced 816064 from that crop. The wheels supplied independent hypotheses for all four positions left uncertain by adaptive verification. The model position posterior is not a calibrated probability of a correct vehicle reading. Fractional placement remains separate.\n\n'
'| Position | Saved OCR | Synthetic | Adaptive | v1 | v2 | v3 |\n|---|---|---|---|---|---|---|\n'
+'\n'.join('| '+' | '.join(r[k] for k in ['index','rapid_digit','synthetic_digit','adaptive_digit','wheels-v1','wheels-v2','wheels-v3'])+' |' for r in od)
+'\n\nThe clipped region crop produced 163064 with v1 and 166064 with v2/v3, showing the effect of missing digit geometry. No end-to-end API improvement is claimed.\n')
false=[r for r in manifest if r['false_acceptance']]
text='# Four false acceptances\n\n'
for r in false:
 text+='- '+Path(r['path']).name+' saved API '+r['rapid']+' versus provisional '+r['expected_reading']+'. '
 vals=[x for x in data['wheels-v3']['results'] if x['path']==r['path']]
 text+='Wheel v3 window hypotheses '+(', '.join(x['prediction'] for x in vals) or 'none available')+'.\n'
md('false_acceptance_analysis.md',text+'\nAgreement does not establish correctness. Decimal-only differences require final-wheel or decimal evidence independent of digit identity. The experimental combination abstains unless adaptive evidence is reliable and agrees with v3.\n')
md('recommended_model.md','# Recommendation\n\n'
'Continue isolated mechanical evaluation with VisionState v3. It recognized the six visible od51 wheels, including the two confused 6s, using a 6.1 MB native ONNX graph and the existing CPU runtime. Its performance across the other saved candidates is inconsistent and strongly affected by crop quality. '
'Retain raw fractional wheel positions and verify panel completeness before considering row constraints. The current experimental decoder rounds each wheel independently and does not port the original application counter logic.\n\n'
'OpenOCR is a useful general-recognition comparator and read all three manually isolated digital controls. Weight licensing needs clarification before a production recommendation. OICWS CRNN performed poorly even on the manual controls in this dataset. No digital specialist has demonstrated a suitable production improvement here.\n\n'+links+'\n')
md('remaining_limitations.md','# Remaining limitations\n\n'
'The evaluation manifest contains all 54 remaining failures and od51. Images without a stored window or usable OCR count are recorded as unavailable. Display categories for previously unlabeled examples were assigned from saved contact sheets, and ambiguity remains. '
'Models ran on at most two previously saved automatic windows per image. Windows are candidate-level observations and may be unrelated, clipped or upside down. The expected reading and the per-cell reference proxy remain provisional. Equal count alone does not guarantee physical correspondence.\n\n'
'VisionState is a water/gas counter model, and its reported dataset statistics do not establish vehicle odometer accuracy. The 100-class output describes angular positions. Rounding bins and context padding can affect partially transitioned wheels. '
'The specialized models supply hypotheses only. The offline hybrid applies a conservative agreement gate without fitting weights to these labels. '
'Manual digital probes were evaluated separately and include a substring case. Automatic dashboard detection was reused from saved results, not newly evaluated. '
'The existing seven-segment gate fails on wide or shifted crops with bezel pixels, weak strokes and connected LCD segments. Manually isolated OpenOCR success supports further localization work.\n\n'
'No production source files were edited and no runtime package was installed. Original hashes are recorded in production_source_hashes.csv. Existing baseline results were reused. The production unit suite was not rerun for this isolated experiment. Experimental scripts passed syntax parsing.\n')
print('reports written',len(allresults),'windows')

