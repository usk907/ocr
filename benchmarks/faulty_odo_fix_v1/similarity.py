from metrics import *
import cv2, numpy as np
files=[Path(l['image']) for l in truth['A']]+[Path(f) for f in (D/'validation.txt').read_text().splitlines()]+[Path('../Downloads/odo4.png'),Path('dataset/raw_images/odo_0415.jpg')]
keys=[ds+str(i) for ds,labels in truth.items() for i in range(1,len(labels)+1)]
hashes=[]
for f,l in zip(files,sum(truth.values(),[]),strict=True):
 assert hashlib.sha256(f.read_bytes()).hexdigest()==l['sha256']
 a=cv2.imread(str(f),cv2.IMREAD_REDUCED_GRAYSCALE_4)
 a=cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA)
 vals=[]
 for turns in range(4):
  block=cv2.dct(np.float32(np.rot90(a,turns)))[:8,:8].flatten()[1:]
  vals.append(int(''.join(map(str,(block>np.median(block)).astype(int))),2))
 hashes.append(vals)
pairs=[]
for i,h in enumerate(hashes):
 for j,g in enumerate(hashes[:i]):
  delta=min((h[0]^k).bit_count() for k in g)
  if delta<=8:
   pairs.append(dict(first=keys[j],second=keys[i],distance=delta,cross_set=keys[i][0]!=keys[j][0]))
save('similarity_flags.csv',pairs)
print(len(pairs),[p for p in pairs if p['cross_set']][:10])
