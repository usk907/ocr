import sys,cv2,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
import main,analysis.reliability as rel
orig=rel.choose
def choose(trials):
 for t in trials:
  if not t.evidence.get('printed'):
   print(t.name,t.value,round(t.strength(),2),t.odo.get('decimalStatus'),t.evidence['dial'])
   t.evidence['printed']=True
 return orig(trials)
rel.choose=choose
for i in sys.argv[1:]:
 a=main.decode_and_resize((D.parent/f"faulty_odo_analysis/debug_images/{i}/original.jpg").read_bytes())
 def rec(imgs):
  r=main.ocr_engine.recognize_txt(imgs)
  for j,(img,text,conf) in enumerate(zip(imgs,r.txts,r.scores)):
   print(j,text,round(conf,2))
   cv2.imwrite(str(D/f'{i}_{j}.png'),img)
  return r
 print(i)
 rel.read_dashboard(a,main.run_ocr,main.enhance_adaptive,main.detect_lighting(a),rec)
