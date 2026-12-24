"""Lightweight local manual odometer reading reviewer (never fabricates or pre-fills OCR guesses).

Launch:
  .\\.venv\\Scripts\\python.exe scripts\\reading_reviewer.py --queue training\\ground_truth\\review_queue_200.json

Open:
  http://127.0.0.1:8795

Saves verified / uncertain / unreadable annotations with automatic timestamped backups
and preserves leading zeros as exact strings.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Odometer Reading Reviewer")
_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {"queue_path": None, "items": []}


class SaveItem(BaseModel):
    index: int
    category: str
    reading: str
    reading_type: str = "odometer"
    status: str  # verified | uncertain | unreadable | pending
    notes: str = ""


def _backup_and_save() -> None:
    qp: Path = _STATE["queue_path"]
    if qp.is_file():
        bdir = qp.parent / "backups"
        bdir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(qp, bdir / f"{qp.stem}_{ts}.json")
    qp.write_text(json.dumps(_STATE["items"], indent=2), encoding="utf-8")
    csv_p = qp.with_suffix(".csv")
    cols = ["image", "sha256", "category", "reading", "reading_type", "verified", "readable", "status", "bbox", "annotation_source", "split", "notes"]
    with csv_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for it in _STATE["items"]:
            row = dict(it)
            row["bbox"] = json.dumps(it.get("bbox")) if it.get("bbox") else ""
            w.writerow(row)


HTML_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Odometer Reading Reviewer</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#16191e;color:#e8eaed;display:flex;height:100vh}
#left{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;overflow:hidden;position:relative;background:#0e1014}
#imgWrap{transform-origin:center center;transition:transform 0.1s}
#img{max-width:85vw;max-height:85vh;display:block}
#right{width:360px;padding:18px;background:#1f242c;border-left:1px solid #333;overflow-y:auto}
input,select,textarea,button{width:100%;box-sizing:border-box;margin:6px 0 12px;padding:8px;border-radius:4px;border:1px solid #444;background:#14171c;color:#fff;font-size:14px}
button{cursor:pointer;background:#2b5c8f;border:none;font-weight:600}
button.v{background:#1b7a3d} button.u{background:#a36e10} button.r{background:#9b2c2c}
.row{display:flex;gap:8px} .row button{flex:1}
.meta{font-size:12px;color:#9aa0a6;margin-bottom:10px}
</style></head>
<body>
<div id="left"><div id="imgWrap"><img id="img" src=""></div></div>
<div id="right">
  <h3 id="title">Loading...</h3>
  <div class="meta" id="meta"></div>
  <label>Category</label>
  <select id="cat"><option value="digital_odometer">digital_odometer</option><option value="analog_odometer">analog_odometer</option><option value="unknown_odometer">unknown_odometer</option></select>
  <label>Reading (exact string, keep leading zeros)</label>
  <input id="reading" placeholder="e.g. 05977.6 or 144969">
  <label>Reading type</label>
  <select id="rtype"><option value="odometer">odometer</option><option value="trip">trip</option><option value="tripA">tripA</option><option value="tripB">tripB</option></select>
  <label>Notes</label>
  <textarea id="notes" rows="2"></textarea>
  <div class="row">
    <button class="v" onclick="save('verified')">Verified (V)</button>
    <button class="u" onclick="save('uncertain')">Uncertain (U)</button>
    <button class="r" onclick="save('unreadable')">Unreadable (R)</button>
  </div>
  <div class="row">
    <button onclick="rotate(-90)">Rot -90°</button>
    <button onclick="rotate(90)">Rot +90°</button>
    <button onclick="zoom(1.25)">Zoom +</button>
    <button onclick="zoom(0.8)">Zoom -</button>
  </div>
  <div class="row">
    <button onclick="go(-1)">Prev (P)</button>
    <button onclick="go(1)">Next (N)</button>
  </div>
  <div class="meta" id="progress"></div>
</div>
<script>
let items=[], idx=0, rot=0, sc=1;
async function init(){ const r=await fetch('/api/items'); items=await r.json(); show(0); }
function show(i){
  idx=Math.max(0,Math.min(items.length-1,i)); rot=0; sc=1; applyTx();
  const it=items[idx];
  document.getElementById('img').src='/api/image/'+idx;
  document.getElementById('title').textContent=`${idx+1}/${items.length}: ${it.image}`;
  document.getElementById('meta').textContent=`status=${it.status} | split=${it.split} | det=${it.baseline_det_status} | sha=${it.sha256.slice(0,12)}`;
  document.getElementById('cat').value=it.category||'unknown_odometer';
  document.getElementById('reading').value=it.reading||'';
  document.getElementById('rtype').value=it.reading_type||'odometer';
  document.getElementById('notes').value=it.notes||'';
  const v=items.filter(x=>x.verified).length, u=items.filter(x=>x.status==='uncertain').length, r=items.filter(x=>x.status==='unreadable').length;
  document.getElementById('progress').textContent=`Verified: ${v} | Uncertain: ${u} | Unreadable: ${r} | Pending: ${items.length-v-u-r}`;
}
function applyTx(){ document.getElementById('imgWrap').style.transform=`rotate(${rot}deg) scale(${sc})`; }
function rotate(d){ rot=(rot+d+360)%360; applyTx(); }
function zoom(f){ sc=Math.max(0.5,Math.min(5,sc*f)); applyTx(); }
function go(d){ show(idx+d); }
async function save(status){
  const body={index:idx,category:document.getElementById('cat').value,reading:document.getElementById('reading').value.trim(),reading_type:document.getElementById('rtype').value,status,notes:document.getElementById('notes').value};
  if(status==='verified' && !body.reading){ alert('Enter exact reading before marking verified.'); return; }
  const resp=await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!resp.ok){ alert(await resp.text()); return; }
  items[idx]=await resp.json();
  if(idx<items.length-1) show(idx+1); else show(idx);
}
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT'||e.target.tagName==='TEXTAREA') return;
  if(e.key==='v'||e.key==='V') save('verified');
  else if(e.key==='u'||e.key==='U') save('uncertain');
  else if(e.key==='r'||e.key==='R') save('unreadable');
  else if(e.key==='n'||e.key==='N') go(1);
  else if(e.key==='p'||e.key==='P') go(-1);
});
init();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


@app.get("/api/items")
def get_items() -> List[Dict[str, Any]]:
    return _STATE["items"]


@app.get("/api/image/{idx}")
def get_image(idx: int) -> FileResponse:
    if idx < 0 or idx >= len(_STATE["items"]):
        raise HTTPException(status_code=404, detail="Invalid index")
    p = ROOT / _STATE["items"][idx]["rel_path"]
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Image missing")
    return FileResponse(p)


@app.post("/api/save")
def save_item(payload: SaveItem) -> Dict[str, Any]:
    if payload.status not in ("verified", "uncertain", "unreadable", "pending"):
        raise HTTPException(status_code=400, detail="Invalid status")
    if payload.index < 0 or payload.index >= len(_STATE["items"]):
        raise HTTPException(status_code=404, detail="Invalid index")
    if payload.status == "verified" and not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", payload.reading.strip()):
        raise HTTPException(status_code=400, detail="Enter the exact visible digits and optional decimal point, preserving leading zeros")
    with _LOCK:
        it = _STATE["items"][payload.index]
        it["category"] = payload.category
        it["reading"] = payload.reading.strip() if payload.status != "unreadable" else ""
        it["reading_type"] = payload.reading_type
        it["status"] = payload.status
        it["verified"] = payload.status == "verified"
        it["readable"] = True if payload.status == "verified" else (False if payload.status == "unreadable" else None)
        it["annotation_source"] = "manual"
        it["notes"] = payload.notes
        it["saved_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _backup_and_save()
        return it


def main() -> None:
    ap = argparse.ArgumentParser(description="Local manual odometer reading reviewer")
    ap.add_argument("--queue", type=Path, default=ROOT / "training" / "ground_truth" / "review_queue_200.json")
    ap.add_argument("--port", type=int, default=8795)
    args = ap.parse_args()
    if not args.queue.is_file():
        raise FileNotFoundError(f"Queue not found: {args.queue}")
    _STATE["queue_path"] = args.queue.resolve()
    _STATE["items"] = json.loads(args.queue.read_text(encoding="utf-8"))
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
