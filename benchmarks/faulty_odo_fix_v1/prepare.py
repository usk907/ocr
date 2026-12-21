import hashlib,csv,json,cv2,datetime,shutil,collections
from pathlib import Path
D=Path(__file__).resolve().parent
B=D.parent/'faulty_odo_analysis'
snap=D/('source_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
snap.mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for pat in ('*.py','requirements.txt','analysis/*.py','parsers/*.py','tests/*.py','benchmarks/evaluate.py'):
 for p in Path('.').glob(pat):
  (snap/p).parent.mkdir(exist_ok=True,parents=True)
  shutil.copy2(p,snap/p)
manifest={}
for p in B.rglob('*'):
 if p.is_file():
  manifest[str(p)]=sha(p)
  if p.suffix in ('.png','.jpg'):assert cv2.imread(str(p)) is not None
(D/'baseline_hashes.json').write_text(json.dumps(manifest))
print(len(manifest),snap)
gt=list(csv.DictReader(open(B/'ground_truth.csv')))
fa=list(csv.DictReader(open(B/'failure_analysis.csv',encoding='utf-8-sig')))
raw=[json.loads(l) for l in (B/'batch_results.jsonl').read_text().splitlines()]
for a,b,c in zip(gt,fa,raw,strict=True):
 r=json.loads((B/f"debug_images/{int(a['id']):02}/trace.json").read_text())
 assert a['sha256']==b['sha256']==c['sha256']==r['sha256']==sha(Path(a['image']))
 assert all(c[k]==v for k,v in r.items() if k not in ('id','width','height'))
print(collections.Counter(b['group'] for b in fa),sum(len(c['passes']) for c in raw))
print((B/'summary.md').read_text(encoding='utf8')[:450])
reg=[x for x in csv.DictReader(open('../ocr_unneeded/cleanup_v2_4/benchmarks/annotation_manifest.csv')) if x['split']=='validation']
for x in reg:assert sha(Path('dataset/raw_images')/x['image'])==x['sha256']
(D/'validation.txt').write_text('\n'.join('dataset/raw_images/'+x['image'] for x in reg))
print(len(reg))

