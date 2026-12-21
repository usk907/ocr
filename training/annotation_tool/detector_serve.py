"""Local review server for the imported 103-proposal queue."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, unquote
import hashlib, json, mimetypes
ROOT=Path(__file__).resolve().parents[1]
IMG=ROOT/'original_images'
DATA=ROOT/'annotations'/'detector_annotations.json'
QUEUE=ROOT/'annotations'/'detector_review_queue.json'
PROGRESS=Path(__file__).with_name('annotation_progress.json')
PAGE=Path(__file__).with_name('detector.html')
def read_json(path): return json.loads(path.read_text(encoding='utf-8'))
def write_json(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');tmp.replace(path)
class H(BaseHTTPRequestHandler):
 def do_GET(self):
  path=urlparse(self.path).path
  if path=='/api/data': body=QUEUE.read_bytes();typ='application/json'
  elif path.startswith('/image/'):
   name=unquote(path[len('/image/'):]);p=(IMG/name).resolve()
   if Path(name).name!=name or p.parent!=IMG.resolve() or not p.is_file():self.send_error(404);return
   body=p.read_bytes();typ=mimetypes.guess_type(p.name)[0] or 'application/octet-stream'
  elif path in ('/','/detector','/review'):body=PAGE.read_bytes();typ='text/html; charset=utf-8'
  else:self.send_error(404);return
  self.send_response(200);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 def do_POST(self):
  if urlparse(self.path).path!='/api/data':self.send_error(404);return
  try:
   obj=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))));previous=read_json(QUEUE);canonical=read_json(DATA)
   if len(obj.get('items',[]))!=len(previous.get('items',[])):raise ValueError('review queue membership is fixed')
   if [x.get('file') for x in obj['items']] != [x.get('file') for x in previous['items']]:raise ValueError('review queue order/membership changed')
   by_file={x['file']:x for x in canonical['items']}
   for x,priorq in zip(obj['items'],previous['items']):
    if x.get('sha256')!=priorq.get('sha256') or x.get('image_id')!=priorq.get('image_id'):raise ValueError('queue identity/hash changed')
    prev=by_file.get(x['file'])
    if prev and prev.get('approved_by_human'):
     if not priorq.get('approved_by_human') or x.get('annotation_status')!='approved_existing_protected':raise ValueError('approved annotation is locked: '+x['file'])
     continue
    path=IMG/x['file'];actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=x['sha256']:raise ValueError('image hash mismatch: '+x['file'])
    b=x.get('bbox_xyxy');w,h=x['width'],x['height']
    if x.get('annotation_status')=='approved':
     if not b or len(b)!=4 or not(0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h):raise ValueError('approved box out of bounds: '+x['file'])
     if x.get('display_type') not in ('mechanical','digital') or not x.get('type_selected_by_human'):raise ValueError('human class selection required: '+x['file'])
     x['approved_by_human']=True;x['annotation_source']='human'
    else:x['approved_by_human']=False
    x['saved_at']=__import__('datetime').datetime.now().astimezone().isoformat(timespec='seconds')
    if not prev:
     prev={'image_id':x['image_id'],'file':x['file'],'sha256':x['sha256'],'width':w,'height':h,'group_id':x.get('group_id'),'bbox_xyxy':None,'display_type':'unknown','approved_by_human':False}
     canonical['items'].append(prev);by_file[x['file']]=prev
    if prev.get('approved_by_human'):continue
    prev.update({k:x.get(k) for k in ('bbox_xyxy','suggested_bbox_xyxy','display_type','type_is_provisional','type_selected_by_human','approved_by_human','annotation_status','annotation_source','approved_at','rejected_at','skipped_at','saved_at','correlation_group_id','semantic_review_status','semantic_review_note')})
   write_json(QUEUE,obj);write_json(DATA,canonical)
   statuses=[x.get('annotation_status') for x in obj['items']]
   progress={'selected':len(obj['items']),'approved':sum(s in ('approved','approved_existing_protected') for s in statuses),'approved_new':sum(s=='approved' for s in statuses),'approved_existing_protected':sum(s=='approved_existing_protected' for s in statuses),'pending':sum(s=='suggestion_pending_review' for s in statuses),'rejected':sum(s=='rejected' for s in statuses),'skipped':sum(s=='skipped' for s in statuses),'updated_at':__import__('datetime').datetime.now().astimezone().isoformat(timespec='seconds')}
   write_json(PROGRESS,progress)
  except Exception as e:self.send_error(400,str(e));return
  self.send_response(200);self.end_headers();self.wfile.write(b'ok')
 def log_message(self,*a):pass
print('Review queue: 103 imported proposals')
print('Open http://127.0.0.1:8765/review')
ThreadingHTTPServer(('127.0.0.1',8765),H).serve_forever()
