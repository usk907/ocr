"""Local source-only packager. Does not install, infer, train or transfer."""
import ast, hashlib, json, shutil, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
legacy=OUT/'legacy'; legacy.mkdir(exist_ok=True)
sources=[ROOT/'analog_deskew.py',ROOT/'parsers/odometer.py']
sources += [p for p in (ROOT/'analysis').rglob('*.py') if '__pycache__' not in p.parts and 'checkpoint' not in p.name]
manifest=[]
for p in sources:
    dest=legacy/p.relative_to(ROOT); dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(p,dest)
    manifest.append({'source':p.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'extraction':'byte-for-byte'})
(legacy/'parsers/__init__.py').write_text('')
# Extract only pure helpers; never import production main (initializes models/server).
p=ROOT/'main.py'; s=p.read_text(); tree=ast.parse(s)
names={'decode_and_resize','detect_lighting','enhance_contrast_and_sharp','enhance_adaptive','make_center_dial_zoom','_normalize_extracted_fields','_is_high_confidence_field','_has_field_conflict','_build_extraction_status'}
constants={'_DAY_GAMMA_LUT','_NIGHT_GAMMA_LUT','_TARGET_FIELDS','_FIELD_ALIASES'}
chunks=['import cv2\nimport numpy as np\nfrom typing import Any, Dict\n']
for n in tree.body:
    selected=isinstance(n,ast.FunctionDef) and n.name in names
    selected |= isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in n.targets)
    if selected:
        chunk=ast.get_source_segment(s,n); chunks.append(chunk)
        manifest.append({'source':'main.py','start':n.lineno,'end':n.end_lineno,'symbol':getattr(n,'name',ast.unparse(n.targets[0]) if isinstance(n,ast.Assign) else ''),'sha256':hashlib.sha256(chunk.encode()).hexdigest(),'extraction':'exact source segment; imports supplied separately'})
(legacy/'local_helpers.py').write_text('\n\n'.join(chunks)+'\n',encoding='utf-8')
(OUT/'SOURCE_PROVENANCE.json').write_text(json.dumps(manifest,indent=2))
print('Preserved',len(sources),'modules plus',len(chunks)-1,'exact main.py segments')
