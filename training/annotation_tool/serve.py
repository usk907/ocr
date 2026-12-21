from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json, urllib.parse
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'annotations'/'annotations.json'; IMG=ROOT/'original_images'
class H(SimpleHTTPRequestHandler):
 def do_GET(self):
  if self.path=='/api/data': self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(DATA.read_bytes());return
  if self.path.startswith('/image/'): self.path='/../original_images/'+urllib.parse.unquote(self.path[7:])
  return super().do_GET()
 def do_POST(self):
  if self.path!='/api/data': self.send_error(404);return
  n=int(self.headers.get('Content-Length',0)); obj=json.loads(self.rfile.read(n));DATA.write_text(json.dumps(obj,indent=2),encoding='utf-8');self.send_response(200);self.end_headers();self.wfile.write(b'ok')
 def translate_path(self,path):
  if path.startswith('/../original_images/'): return str(IMG/Path(urllib.parse.unquote(path).name))
  return str(Path(__file__).parent/'index.html')
print('Open http://127.0.0.1:8765');ThreadingHTTPServer(('127.0.0.1',8765),H).serve_forever()
