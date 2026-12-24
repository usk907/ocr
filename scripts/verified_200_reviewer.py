"""Local verified_200 reviewer. Explicit approvals only, with persistent audit history."""
from __future__ import annotations

import argparse
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from verified_200_dataset import ROOT, OUT, read_json, atomic_json, export, hash_bytes

app=FastAPI(title='Verified 200 Odometer Reviewer')
LOCK=threading.Lock()


class Review(BaseModel):
    sha256: str
    reviewer: str
    status: str
    exact_mileage: str = ''
    odometer_type: str
    notes: str = ''
    explicitly_approved: bool = False


class ManualCrop(BaseModel):
    sha256: str
    reviewer: str
    normalized_bounds: list[float]


def rows():
    return read_json(OUT/'annotations.json')


def find(items,item_id):
    for item in items:
        if item['id']==item_id:return item
    raise HTTPException(404,'Unknown image')


def safe_image(item):
    path=(ROOT/item['image_path']).resolve()
    if not path.is_relative_to(ROOT.resolve()) or not path.is_file() or hash_bytes(path)!=item['sha256']:
        raise HTTPException(409,'Image missing or hash mismatch')
    return path


def check_edit(items,item,sha,reviewer):
    if any(not r['ocr_complete'] for r in items):
        raise HTTPException(409,'Automatic labeling is still running; edits unlock after preprocessing completes.')
    if sha!=item['sha256']:raise HTTPException(409,'Review hash does not match current item')
    safe_image(item)
    if not reviewer.strip():raise HTTPException(400,'Enter reviewer identity')


def priority(item):
    evidence=item.get('evidence') or {};risks=evidence.get('risk_flags',[])
    # Priority only, never implicit trust. Disagreement and incomplete cases first.
    state=item['review_status']
    return (state in ('human_verified','unreadable'),not bool(evidence.get('competing_mileage_strings') or 'possible_missing_leading_digits' in risks or 'decimal_position_disagreement' in risks),state!='needs_review',bool(item.get('ocr_proposal')),item['image'])


@app.get('/api/items')
def list_items():
    items=rows()
    return {'items':[{k:r.get(k) for k in ('id','image','sha256','split','odometer_type','review_status','approved','ocr_proposal','ocr_complete')} for r in sorted(items,key=priority)],'progress':read_json(OUT/'review_status.json'),'editing_enabled':all(r['ocr_complete'] for r in items)}


@app.get('/api/item/{item_id}')
def item_detail(item_id:str):
    item=find(rows(),item_id);e=item.get('evidence') or {}
    # Keep raw evidence in the export; the review panel shows the decision-relevant subset.
    return {**item,'evidence':{k:e.get(k) for k in ('proposal_source','baseline_prediction','public_candidate','accepted','redo','decision','crop_geometry','crop_numeric_candidates','explicit_trip_values','competing_mileage_strings','risk_flags','independent_agreement_strings','independent_disagreements','independent_recognition','visual_inspection')}}


@app.get('/api/image/{item_id}')
def image_file(item_id:str):
    return FileResponse(safe_image(find(rows(),item_id)))


@app.get('/api/crop/{item_id}')
def crop_file(item_id:str):
    item=find(rows(),item_id);relative=item.get('manual_crop_path') or item.get('crop_path')
    if not relative:raise HTTPException(404,'No prepared crop yet')
    p=(OUT/relative).resolve()
    if not p.is_relative_to(OUT.resolve()) or not p.is_file():raise HTTPException(404,'Crop missing')
    return FileResponse(p)


@app.post('/api/crop/{item_id}')
def save_crop(item_id:str,payload:ManualCrop):
    with LOCK:
        items=rows();item=find(items,item_id);check_edit(items,item,payload.sha256,payload.reviewer)
        bounds=payload.normalized_bounds
        if len(bounds)!=4 or not all(0<=v<=1 for v in bounds) or bounds[2]<=bounds[0] or bounds[3]<=bounds[1]:raise HTTPException(400,'Invalid crop selection')
        img=cv2.imread(str(safe_image(item)))
        h,w=img.shape[:2];x1,y1=int(bounds[0]*w),int(bounds[1]*h);x2,y2=int(np.ceil(bounds[2]*w)),int(np.ceil(bounds[3]*h))
        if x2-x1<8 or y2-y1<8:raise HTTPException(400,'Crop is too small')
        crop=img[y1:y2,x1:x2];scale=min(4.0,1000/max(crop.shape[:2]));crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        directory=OUT/'manual_crops';directory.mkdir(exist_ok=True)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');path=directory/f'{item_id}_{stamp}.jpg'
        if not cv2.imwrite(str(path),crop):raise HTTPException(500,'Crop save failed')
        item['manual_crop_path']=str(path.relative_to(OUT));item.setdefault('manual_crop_history',[]).append({'crop_path':item['manual_crop_path'],'reviewer':payload.reviewer.strip(),'sha256':item['sha256'],'bounds_xyxy':[x1,y1,x2,y2],'time':stamp})
        atomic_json(OUT/'annotations.json',items);export(items)
        return {'crop_path':item['manual_crop_path']}


@app.post('/api/save/{item_id}')
def save(item_id:str,payload:Review):
    if payload.status not in ('human_verified','needs_review','unreadable'):raise HTTPException(400,'Invalid human review state')
    if payload.odometer_type not in ('analog_odometer','digital_odometer','unknown_odometer'):raise HTTPException(400,'Invalid odometer type')
    text=payload.exact_mileage.strip()
    if payload.status=='human_verified' and (not payload.explicitly_approved or not re.fullmatch(r'[0-9]+(?:\.[0-9]+)?',text)):
        raise HTTPException(400,'Confirm the visible numeric string and decimal placement explicitly.')
    with LOCK:
        items=rows();item=find(items,item_id);check_edit(items,item,payload.sha256,payload.reviewer)
        stamp=datetime.now(timezone.utc).isoformat(timespec='seconds');reviewer=payload.reviewer.strip()
        # Preserve provenance of existing entries even when they are reviewed again.
        item.setdefault('historical_human_verified',bool(item['approved'] and item['reviewed_at'] is None))
        item.setdefault('review_history',[]).append({'previous_status':item['review_status'],'previous_exact_mileage':item['exact_mileage'],'previous_source':item['ground_truth_source'],'previous_reviewer':item['reviewer'],'status':payload.status,'exact_mileage':text if payload.status=='human_verified' else None,'reviewer':reviewer,'sha256':item['sha256'],'explicitly_approved':payload.status=='human_verified' and payload.explicitly_approved,'reviewed_at':stamp,'notes':payload.notes})
        item.update(review_status=payload.status,approved=payload.status=='human_verified',exact_mileage=text if payload.status=='human_verified' else None,ground_truth_source='manual verified_200 review' if payload.status in ('human_verified','unreadable') else None,reviewer=reviewer,reviewed_at=stamp,notes=payload.notes,odometer_type=payload.odometer_type,draft_mileage=text if payload.status=='needs_review' else None)
        atomic_json(OUT/'annotations.json',items);export(items)
        return {'item':item,'progress':read_json(OUT/'review_status.json')}


HTML='''<!doctype html><html><head><meta charset="utf-8"><title>Odometer review · 200 images</title><style>
*{box-sizing:border-box}body{margin:0;background:#12161d;color:#e5e9ef;font-family:Segoe UI,Arial,sans-serif}header{padding:12px 20px;border-bottom:1px solid #344054;display:flex;justify-content:space-between;align-items:center;gap:20px}h1{font-size:18px;margin:0}#stats{font-size:13px;color:#a7c8e0}main{display:grid;grid-template-columns:minmax(0,1fr) 350px;min-height:calc(100vh - 54px)}#visual{display:grid;grid-template-columns:1fr 1fr;gap:13px;padding:16px;min-width:0;align-items:start}.panel{background:#1c242f;border:1px solid #303d50;border-radius:8px;overflow:hidden;min-width:0}.panel h2{font-size:14px;padding:10px;margin:0}.canvas{height:58vh;overflow:auto;background:#080b10;display:flex;align-items:flex-start;justify-content:center;position:relative}.imgwrap{display:inline-block;position:relative;max-width:100%}.canvas img{max-width:100%;display:block;transform-origin:top left}.canvas canvas{position:absolute;inset:0;width:100%;height:100%;touch-action:none}.controls{padding:8px;display:flex;flex-wrap:wrap;gap:6px}.controls button{width:auto;margin:0;font-size:12px}.aside{padding:16px;background:#1b232d;overflow-y:auto;border-left:1px solid #344054}label{display:block;font-size:12px;color:#a7b5c8;margin:10px 0 3px}input,select,textarea,button{font:inherit;color:#e5e9ef;background:#101722;border:1px solid #40536a;border-radius:5px;padding:8px;width:100%}button{cursor:pointer;margin-top:6px}button:disabled{opacity:.5;cursor:default}#proposal{font-size:24px;letter-spacing:.08em;color:#b3d7ff;margin:5px 0}.tag{font-size:12px;color:#dcb56b;line-height:1.5}#approve{background:#255f43;border-color:#43a478}#unreadable{background:#702c31;border-color:#a75b60}#needs{background:#67532a}#message{font-size:12px;color:#ffd085;white-space:pre-wrap}.meta{font-size:12px;color:#a7b5c8;word-break:break-all}.nav{display:flex;gap:8px}.nav button{flex:1}pre{white-space:pre-wrap;font-size:12px;margin:8px 0;color:#b1c1d3}#confirm{width:auto}#approvalLabel{display:flex;gap:7px;align-items:center;color:#e5e9ef}.small{font-size:12px;color:#9eb0c1}.cropmode{cursor:crosshair}@media(max-width:1050px){main{grid-template-columns:1fr}.aside{border-left:0}.canvas{height:45vh}}
</style></head><body><header><h1>Odometer ground-truth review</h1><div id="stats">Loading…</div></header><main><section id="visual"><div class="panel"><h2>Original photograph</h2><div class="canvas"><div class="imgwrap" id="originalWrap"><img id="original"><canvas id="selection" hidden></canvas></div></div><div class="controls"><button onclick="rotate('original',-90)">↶ Rotate</button><button onclick="rotate('original',90)">Rotate ↷</button><button onclick="zoom('original',1.25)">Zoom +</button><button onclick="zoom('original',.8)">Zoom −</button><button onclick="selectCrop()">Select display crop</button><button id="saveCrop" onclick="persistCrop()" disabled>Save selected crop</button></div></div><div class="panel"><h2>Enlarged display crop</h2><div class="canvas"><img id="crop"></div><div class="controls"><button onclick="rotate('crop',-90)">↶ Rotate</button><button onclick="rotate('crop',90)">Rotate ↷</button><button onclick="zoom('crop',1.25)">Zoom +</button><button onclick="zoom('crop',.8)">Zoom −</button></div><div class="controls small" id="cropSource"></div></div></section><aside class="aside"><div id="name"></div><div class="meta" id="meta"></div><label for="reviewer">Reviewer identity</label><input id="reviewer" autocomplete="name" placeholder="Your name or review ID"><label>AI proposal (unapproved)</label><div id="proposal">—</div><button onclick="useProposal()">Copy proposal to edit field</button><div id="risk" class="tag"></div><pre id="evidence"></pre><label for="type">Odometer type</label><select id="type"><option value="digital_odometer">Digital</option><option value="analog_odometer">Mechanical / analog</option><option value="unknown_odometer">Unknown</option></select><label for="reading">Exact visible mileage</label><input id="reading" inputmode="decimal" autocomplete="off" placeholder="e.g. 05977.6"><label for="notes">Review notes</label><textarea id="notes" rows="3"></textarea><label id="approvalLabel"><input id="confirm" type="checkbox"> I inspected the actual odometer and confirm every digit and decimal.</label><button id="approve" onclick="save('human_verified')">Approve exact mileage</button><button id="needs" onclick="save('needs_review')">Save as needs review</button><button id="unreadable" onclick="save('unreadable')">Mark unreadable</button><div class="nav"><button onclick="go(-1)">Previous</button><button onclick="go(1)">Next</button></div><div id="message" aria-live="polite"></div></aside></main><script>
let items=[],index=0,active=null,editing=false,bounds=null,drag=null,tx={original:{r:0,z:1},crop:{r:0,z:1}};const $=id=>document.getElementById(id);$('reviewer').value=localStorage.getItem('verified200Reviewer')||'';
function msg(s){$('message').textContent=s}async function request(path,options){const r=await fetch(path,options);if(!r.ok){let j=await r.json().catch(()=>({detail:r.statusText}));throw Error(j.detail||r.statusText)}return r.json()}
function progress(p){$('stats').textContent=`${p.verified_benchmark_size}/${p.selected} verified · ${p.awaiting_review} awaiting review · ${p.unreadable} unreadable · ${p.ocr_completed} OCR processed`}
async function init(){try{let r=await request('/api/items');items=r.items;editing=r.editing_enabled;progress(r.progress);let resume=localStorage.getItem('verified200Current');let i=items.findIndex(x=>x.id===resume);await show(i>=0?i:0)}catch(e){msg(e.message)}}
function transform(which){let t=tx[which];$(which).style.transform=`rotate(${t.r}deg) scale(${t.z})`}
function rotate(which,d){tx[which].r+=d;transform(which)}function zoom(which,s){tx[which].z=Math.max(.5,Math.min(5,tx[which].z*s));transform(which)}
async function show(i){index=Math.max(0,Math.min(items.length-1,i));try{active=await request('/api/item/'+items[index].id);localStorage.setItem('verified200Current',active.id);bounds=null;$('selection').hidden=true;$('saveCrop').disabled=true;tx={original:{r:0,z:1},crop:{r:0,z:1}};transform('original');transform('crop');$('original').src='/api/image/'+active.id;$('crop').src='/api/crop/'+active.id+'?t='+Date.now();$('name').textContent=`${index+1}/${items.length} · ${active.image}`;$('meta').textContent=`${active.review_status} | ${active.split} | ${active.sha256}`;$('proposal').textContent=active.ocr_proposal||'No proposal';$('type').value=active.odometer_type;$('reading').value=active.exact_mileage||active.draft_mileage||'';$('notes').value=active.notes||'';$('confirm').checked=false;let e=active.evidence||{},c=active.confidence||{};$('risk').textContent=(e.risk_flags||[]).join(' • ');$('evidence').textContent=`V2: ${e.baseline_prediction||'—'}\nV2 heuristic: ${c.v2_heuristic??'—'}; recognition: ${c.v2_recognition??'—'}\nCrop observations: ${Object.keys(e.crop_numeric_candidates||{}).join(', ')||'—'}\nOther mileage strings: ${(e.competing_mileage_strings||[]).join(', ')||'—'}\nTrip-labelled: ${(e.explicit_trip_values||[]).join(', ')||'—'}\nIndependent OpenOCR: ${(e.independent_recognition?.outputs||[]).map(x=>x.recognizer_text).join(', ')||'—'}\nIndependent disagreements: ${(e.independent_disagreements||[]).map(x=>x.rapid+' / '+x.openocr).join(', ')||'—'}\nVisual AI candidate (unapproved): ${e.visual_inspection?.visual_candidate||'—'}\nVisual assessment: ${e.visual_inspection?.note||'—'}`;$('cropSource').textContent=active.manual_crop_path?'Human-selected crop':(e.crop_geometry?.source||'No crop yet');for(let b of ['approve','needs','unreadable'])$(b).disabled=!editing;msg(editing?'':'Automatic processing is active; review is read-only until all images have completed.')}catch(e){msg(e.message)}}
function useProposal(){if(active?.ocr_proposal)$('reading').value=active.ocr_proposal}function go(d){show(index+d)}
function reviewer(){let v=$('reviewer').value.trim();if(!v)throw Error('Enter reviewer identity.');localStorage.setItem('verified200Reviewer',v);return v}
async function save(status){try{let body={sha256:active.sha256,reviewer:reviewer(),status,exact_mileage:$('reading').value,odometer_type:$('type').value,notes:$('notes').value,explicitly_approved:$('confirm').checked};let r=await request('/api/save/'+active.id,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});progress(r.progress);items[index].review_status=r.item.review_status;msg('Saved');await show(Math.min(index+1,items.length-1))}catch(e){msg(e.message)}}
function selectCrop(){if(!editing){msg('Wait for automatic processing to finish.');return}tx.original={r:0,z:1};transform('original');let c=$('selection'),img=$('original');c.width=img.clientWidth;c.height=img.clientHeight;c.hidden=false;c.className='cropmode';bounds=null;$('saveCrop').disabled=true;msg('Drag around the entire odometer display on the original photograph.');}
const canvas=$('selection');function position(e){let r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))]}
function draw(a,b){let ctx=canvas.getContext('2d');ctx.clearRect(0,0,canvas.width,canvas.height);ctx.strokeStyle='#00ff65';ctx.lineWidth=2;ctx.strokeRect(a[0]*canvas.width,a[1]*canvas.height,(b[0]-a[0])*canvas.width,(b[1]-a[1])*canvas.height)}
canvas.onpointerdown=e=>{drag=position(e);canvas.setPointerCapture(e.pointerId)};canvas.onpointermove=e=>{if(drag)draw(drag,position(e))};canvas.onpointerup=e=>{if(!drag)return;let p=position(e);bounds=[Math.min(drag[0],p[0]),Math.min(drag[1],p[1]),Math.max(drag[0],p[0]),Math.max(drag[1],p[1])];drag=null;$('saveCrop').disabled=false};async function persistCrop(){try{await request('/api/crop/'+active.id,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sha256:active.sha256,reviewer:reviewer(),normalized_bounds:bounds})});await show(index);msg('Human-selected display crop saved. Reading remains independent.')}catch(e){msg(e.message)}}
init();</script></body></html>'''


@app.get('/',response_class=HTMLResponse)
def index():return HTML


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=8796);args=ap.parse_args()
    uvicorn.run(app,host='127.0.0.1',port=args.port,log_level='warning')
