import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import main,cv2,numpy as np
from analysis.reliability import rectify_candidate,contrasting_cell
from analysis.decimal_wheel import analyze_decimal_wheel
out=Path('benchmarks/urgent_ocr_fix/debug_images');out.mkdir(exist_ok=True)
records=list(map(json.loads,Path('benchmarks/urgent_ocr_fix/smoke_v1.jsonl').open()))
canvas=np.full((len(records)*110,650,3),235,np.uint8)
for index,r in enumerate(records):
 image=main.decode_and_resize(Path(r['path']).read_bytes())
 trials=[t for t in r['trials'] if t['value'] is not None and t['family'] in ('full','adaptive')]
 trials.sort(key=lambda t:(t['pick']['digits']==6,t['strength']),reverse=True)
 if not trials:continue
 t=trials[0];ori=t['orientation'];frame=image if not ori else cv2.rotate(image,[None,cv2.ROTATE_90_CLOCKWISE,cv2.ROTATE_90_COUNTERCLOCKWISE,cv2.ROTATE_180][ori])
 if t['family']=='adaptive':frame=main.enhance_adaptive(frame,main.detect_lighting(image))
 crop=rectify_candidate(frame,t['pick'])
 if crop is None:continue
 cv2.imwrite(str(out/(Path(r['path']).stem.replace(' ','_')+'.png')),crop)
 h,w=crop.shape[:2];box=[[0,0],[w-1,0],[w-1,h-1],[0,h-1]]
 print(Path(r['path']).name,t['trial'],t['pick']['raw'],contrasting_cell(crop),analyze_decimal_wheel(crop,box)['status'])
 im=cv2.resize(crop,(430,80));canvas[index*110:index*110+80,:430]=im
 cv2.putText(canvas,Path(r['path']).name,(435,index*110+40),0,.5,(0,0,0),1)
cv2.imwrite(str(out/'rectified_candidates.jpg'),canvas)

