"""Package a fully reviewed, human-approved YOLO dataset for Colab."""
from pathlib import Path
import json,zipfile
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'detector_dataset';QUEUE=ROOT/'annotations'/'detector_review_queue.json';NOTEBOOK=ROOT/'colab'/'train_odometer_detector.ipynb';DEST=ROOT/'odometer_detector_colab.zip'
queue=json.loads(QUEUE.read_text(encoding='utf-8'));resolved={'approved','approved_existing_protected','rejected','skipped'};pending=[x for x in queue['items'] if x.get('annotation_status') not in resolved]
if pending:raise SystemExit(f"Review incomplete: {len(pending)} of {len(queue['items'])} proposals unresolved.")
if not NOTEBOOK.is_file() or not (DATA/'data.yaml').is_file():raise SystemExit('Missing notebook or approved dataset export; run export_detector.py first.')
for split in ('train','val','test'):
 if not any((DATA/'images'/split).glob('*')):raise SystemExit(f'Empty {split} split; approve more boxes and rerun export.')
readme="""# Odometer detector Colab package\n\n1. Upload this ZIP to Google Drive at `MyDrive/odometer/odometer_detector_colab.zip`.\n2. Open `train_odometer_detector.ipynb` in Google Colab and select a GPU runtime.\n3. Run cells in order. The notebook validates images, YOLO labels, classes, hashes, provenance, and group split leakage before training.\n4. Only human-approved boxes are exported. Model-generated proposals remain provisional.\n\nThe internal test split is drawn from this source corpus and is not an independently collected external evaluation set.\n\n## License\nYOLO11 code, pretrained weights, and models trained with Ultralytics default to AGPL-3.0. Proprietary/commercial use generally requires either releasing the covered project under AGPL-3.0 or obtaining an applicable Ultralytics Enterprise License. Verify current terms and image/data rights before commercial deployment.\n"""
rootname='odometer_detector_colab'
with zipfile.ZipFile(DEST,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in DATA.rglob('*'):
  if p.is_file():z.write(p,(Path(rootname)/'dataset'/p.relative_to(DATA)).as_posix())
 z.write(NOTEBOOK,(Path(rootname)/'train_odometer_detector.ipynb').as_posix())
 prov=ROOT/'annotations'/'ai_visual_import_manifest.csv'
 if prov.is_file():z.write(prov,(Path(rootname)/'annotation_provenance'/'ai_visual_import_manifest.csv').as_posix())
 z.write(ROOT/'MODEL_LICENSE.md',(Path(rootname)/'MODEL_LICENSE.md').as_posix());z.writestr((Path(rootname)/'README.md').as_posix(),readme)
print(f'Created {DEST} ({DEST.stat().st_size} bytes)')
