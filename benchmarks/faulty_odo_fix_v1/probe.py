from pathlib import Path
import sys,cv2
sys.path.insert(0,str(Path.cwd()))
from analysis.detector import DisplayDetector
det=DisplayDetector("runs/odo_detector/weights/best.onnx")
for i in (7,14,15,34,44,52,54,58,59,65,80):
 a=cv2.imread(f"benchmarks/faulty_odo_analysis/debug_images/{i:02}/original.jpg")
 print(i,a.shape,[(b['box'],round(b['score'],2)) for b in det.detect(a)])
