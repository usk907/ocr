'use strict';

const $=s=>document.querySelector(s), clone=x=>JSON.parse(JSON.stringify(x));

let state={images:[],splits:{}},index=0,row=null,a=null,img=null,tool='box',undo=[],redo=[],poly=[],drag=null,replaceVerified=false,saveTimer=null;

let camera={x:0,y:0,z:1},M=[1,0,0,0,1,0,0,0,1],E=M,undoBusy=false;

const canvas=$('#canvas'),ctx=canvas.getContext('2d');

async function api(path,body,method='POST'){const r=await fetch(path,{method,headers:{'Content-Type':'application/json'},...(body===undefined?{}:{body:JSON.stringify(body)})});let x=await r.json();if(!r.ok)throw Error(x.detail||JSON.stringify(x));return x}

function msg(s,error=false){$('#message').textContent=s;$('#message').className=error?'error':''}

async function action(f){try{await f()}catch(e){msg(e.message,true)}}

function mul(a,b){let c=Array(9).fill(0);for(let i=0;i<3;i++)for(let j=0;j<3;j++)for(let k=0;k<3;k++)c[i*3+j]+=a[i*3+k]*b[k*3+j];return c}

function inverse(a){let [A,B,C,D,F,G,H,I,J]=a,det=A*(F*J-G*I)-B*(D*J-G*H)+C*(D*I-F*H);return [(F*J-G*I)/det,(C*I-B*J)/det,(B*G-C*F)/det,(G*H-D*J)/det,(A*J-C*H)/det,(C*D-A*G)/det,(D*I-F*H)/det,(B*H-A*I)/det,(A*F-B*D)/det]}

function point(p,m){let z=m[6]*p[0]+m[7]*p[1]+m[8];return [(m[0]*p[0]+m[1]*p[1]+m[2])/z,(m[3]*p[0]+m[4]*p[1]+m[5])/z]}

function matrices(){let w=row.w,h=row.h;E=({1:[1,0,0,0,1,0,0,0,1],2:[-1,0,w,0,1,0,0,0,1],3:[-1,0,w,0,-1,h,0,0,1],4:[1,0,0,0,-1,h,0,0,1],5:[0,1,0,1,0,0,0,0,1],6:[0,-1,h,1,0,0,0,0,1],7:[0,-1,h,-1,0,w,0,0,1],8:[0,1,0,-1,0,w,0,0,1]})[row.exif]||[1,0,0,0,1,0,0,0,1];let rad=(Number(a.orientation)+Number(a.fine_angle))*Math.PI/180,c=Math.cos(rad),s=Math.sin(rad);M=mul([c,-s,0,s,c,0,0,0,1],E);let q=[[0,0],[w,0],[w,h],[0,h]].map(p=>point(p,M));M[2]-=Math.min(...q.map(p=>p[0]));M[5]-=Math.min(...q.map(p=>p[1]));return [Math.max(...q.map(p=>p[0]))-Math.min(...q.map(p=>p[0])),Math.max(...q.map(p=>p[1]))-Math.min(...q.map(p=>p[1]))]}

function screen(p){p=point(p,M);return [p[0]*camera.z+camera.x,p[1]*camera.z+camera.y]}

function raw(p){return point([(p[0]-camera.x)/camera.z,(p[1]-camera.y)/camera.z],inverse(M))}

function clamp(p){return [Math.max(0,Math.min(row.w,p[0])),Math.max(0,Math.min(row.h,p[1]))]}

function quad(){if(a.polygon)return a.polygon;if(a.bbox){let [x,y,r,b]=a.bbox;return [[x,y],[r,y],[r,b],[x,b]]}return null}

function fit(){if(!row)return;let [w,h]=matrices(),r=canvas.getBoundingClientRect();camera.z=Math.min((r.width-40)/w,(r.height-40)/h);camera.x=(r.width-w*camera.z)/2;camera.y=(r.height-h*camera.z)/2;draw()}

function stroke(q,color,dash=false){if(!q?.length)return;ctx.beginPath();q.map(screen).forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));if(q.length>2)ctx.closePath();ctx.strokeStyle=color;ctx.lineWidth=2;ctx.setLineDash(dash?[6,4]:[]);ctx.stroke();ctx.setLineDash([])}

function draw(){let r=canvas.getBoundingClientRect(),d=window.devicePixelRatio||1;canvas.width=Math.round(r.width*d);canvas.height=Math.round(r.height*d);ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,r.width,r.height);if(!row||!img)return;matrices();let t=mul([camera.z,0,camera.x,0,camera.z,camera.y,0,0,1],mul(M,inverse(E)));ctx.save();ctx.transform(t[0],t[3],t[1],t[4],t[2],t[5]);ctx.filter=`contrast(${$('#contrast').value}%) grayscale(${$('#gray').checked?1:0})`;ctx.drawImage(img,0,0);ctx.restore();for(let p of a.proposals||[])if(p.status==='pending')stroke(p.polygon,'#ffbe43',true);stroke(quad(),'#52ebbf');stroke(poly,'#85caff');if(tool==='edit'&&quad())for(let p of quad().map(screen)){ctx.fillStyle='#fff';ctx.fillRect(p[0]-5,p[1]-5,10,10)}}

const fields={orientation:['Reading clockwise rotation',[0,90,180,270]],fine_angle:['Fine clockwise angle','number'],digits:['Raw displayed digits','text'],mileage:['Manually verified mileage','text'],unit:['Unit',['unknown','km','miles']],display_type:['Display type',['unknown','mechanical','digital']],decimal_present:['Decimal present',['unknown','yes','no']],decimal_position:['Decimal after N digits','number'],fractional_wheel:['Fractional wheel',['unknown','yes','no']],glare:['Glare',['unknown','none','mild','severe']],blur:['Blur',['unknown','none','mild','severe']],partially_visible:['Partially visible','check'],region_visible:['Odometer visible','check'],readable:['Reading readable','check'],hard_negative:['Hard negative','check'],negative_reason:['Negative reason',['','speedometer','fuel_indicator','trip_meter','dashboard_text','other']],vehicle_group:['Vehicle group','text'],dashboard_group:['Dashboard group','text'],status:['Annotation status',['unannotated','draft','completed','skipped']],human_verified:['Human verified','check'],notes:['Notes','textarea']};

function snapshot(){if(a){undo.push(clone(a));if(undo.length>100)undo.shift();redo=[]}}

function canEdit(){if(row?.annotation.human_verified&&!replaceVerified){msg('Verified record locked. Use Unlock and explicitly confirm replacement.',true);return false}return !!a}

function changed(){renderFields();renderProposals();draw();if(a.status==='completed'){clearTimeout(saveTimer);saveTimer=setTimeout(()=>action(save),650)}}

function renderFields(){let root=$('#fields');root.replaceChildren();if(!a)return;for(let [key,[label,type]] of Object.entries(fields)){let wrap=document.createElement('label');wrap.textContent=label;let el;if(Array.isArray(type)){el=document.createElement('select');for(let v of type){let option=document.createElement('option');option.value=v;option.textContent=v||'—';el.append(option)}}else if(type==='textarea'){el=document.createElement('textarea');wrap.className='wide'}else{el=document.createElement('input');el.type=type==='check'?'checkbox':type;if(type==='check')wrap.className='check'}el.dataset.field=key;if(type==='check')el.checked=!!a[key];else el.value=a[key]??'';el.disabled=row.annotation.human_verified&&!replaceVerified;el.onchange=()=>{if(!canEdit())return;snapshot();a[key]=type==='check'?el.checked:(type==='number'?(el.value===''&&key==='decimal_position'?null:Number(el.value)):key==='orientation'?Number(el.value):el.value);changed()};wrap.append(el);root.append(wrap)}}

function renderProposals(){let root=$('#proposals');root.replaceChildren();for(let p of a?.proposals||[]){let box=document.createElement('div');box.className='proposal';box.textContent=`${p.source} · class ${p.class_id} · confidence ${p.confidence===null?'unknown':p.confidence?.toFixed(3)} · ${p.orientation}° + ${p.fine_angle||0}° · ${p.status}`;for(let [text,status] of [['Accept / correct','accepted'],['Reject','rejected']]){let b=document.createElement('button');b.textContent=text;b.onclick=()=>{if(!canEdit())return;snapshot();p.status=status;if(status==='accepted'){a.polygon=clone(p.polygon);a.bbox=null;a.region_visible=true;a.hard_negative=false;a.human_verified=false;tool='edit';a.status='draft'}changed()};box.append(b)}root.append(box)}if(!root.children.length)root.textContent='No proposals. Manual annotation is always available.'}

function filtered(){return state.images.filter(r=>{let x=r.annotation;switch($('#filter').value){case'annotated':return x.status==='completed';case'unannotated':return ['unannotated','draft'].includes(x.status);case'unreadable':return x.region_visible&&!x.readable;case'hard_negative':return x.hard_negative;default:return true}})}

async function refresh(){state=await api('/api/state',undefined,'GET');let verified=state.images.filter(r=>r.annotation.human_verified).length;$('#progress').textContent=`${state.images.length} images · ${verified} verified · ${state.split_reviewed?'splits finalized':'splits require review'}`;$('#directory').value=state.root||''}

async function show(i){clearTimeout(saveTimer);if(a&&JSON.stringify(a)!==JSON.stringify(row.annotation))await save();let list=filtered();if(!list.length){msg('No images match this filter');return}index=Math.max(0,Math.min(i,list.length-1));row=list[index];a=clone(row.annotation);undo=[];redo=[];poly=[];replaceVerified=false;$('#imageName').textContent=`${index+1}/${list.length} · ${row.path}`;$('#identity').textContent=`${row.w} × ${row.h} original · EXIF ${row.exif} · revision ${row.version}\nID ${row.id} · SHA256 ${row.sha}`;$('#partition').value=state.splits[row.id]||'train';renderFields();renderProposals();$('#empty').style.display='none';const id=row.id;let next=new Image();next.onload=()=>{if(row.id===id){img=next;fit()}};next.onerror=()=>msg('Image failed to load; check original hash and file accessibility',true);next.src='/api/image/'+id;await api('/api/cursor/'+id,{})}

async function save(){if(!row)return;clearTimeout(saveTimer);if(JSON.stringify(a)===JSON.stringify(row.annotation))return;const saved=await api('/api/annotation/'+row.id,{annotation:a,version:row.version,confirm_replace_verified:replaceVerified},'PUT');row=saved;a=clone(saved.annotation);let n=state.images.findIndex(r=>r.id===row.id);state.images[n]=row;replaceVerified=false;renderFields();renderProposals();msg('Saved transactionally · revision '+row.version);$('#progress').textContent=`${state.images.length} images · ${state.images.filter(r=>r.annotation.human_verified).length} verified · splits require review`}

function pos(e){let r=canvas.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]}

canvas.onpointerdown=e=>{if(!a)return;canvas.focus();let p=pos(e);canvas.setPointerCapture(e.pointerId);if(tool==='pan'||e.button===1){drag={kind:'pan',start:p,camera:{...camera}};return}if(!canEdit())return;let q=clamp(raw(p));if(tool==='polygon'){if(!poly.length)snapshot();poly.push(q);if(poly.length===4){a.polygon=poly;a.bbox=null;poly=[];a.region_visible=true;a.hard_negative=false;a.human_verified=false;changed()}draw();return}snapshot();if(tool==='box')drag={kind:'box',start:q};else if(tool==='edit'&&quad()){let corners=quad().map(screen),handle=corners.findIndex(v=>Math.hypot(v[0]-p[0],v[1]-p[1])<12);drag={kind:'edit',start:q,handle,original:clone(quad())}}};

canvas.onpointermove=e=>{if(!drag)return;let p=pos(e);if(drag.kind==='pan'){camera.x=drag.camera.x+p[0]-drag.start[0];camera.y=drag.camera.y+p[1]-drag.start[1];draw();return}let q=clamp(raw(p));if(drag.kind==='box'){a.bbox=[Math.min(q[0],drag.start[0]),Math.min(q[1],drag.start[1]),Math.max(q[0],drag.start[0]),Math.max(q[1],drag.start[1])];a.polygon=null}else{let polygon=clone(drag.original);if(drag.handle>=0){if(a.bbox&&!a.polygon){let opposite=polygon[(drag.handle+2)%4];a.bbox=[Math.min(q[0],opposite[0]),Math.min(q[1],opposite[1]),Math.max(q[0],opposite[0]),Math.max(q[1],opposite[1])]}else{polygon[drag.handle]=q;a.polygon=polygon}}else{let dx=q[0]-drag.start[0],dy=q[1]-drag.start[1];dx=Math.max(-Math.min(...polygon.map(p=>p[0])),Math.min(dx,row.w-Math.max(...polygon.map(p=>p[0]))));dy=Math.max(-Math.min(...polygon.map(p=>p[1])),Math.min(dy,row.h-Math.max(...polygon.map(p=>p[1]))));polygon=polygon.map(p=>[p[0]+dx,p[1]+dy]);if(a.bbox&&!a.polygon)a.bbox=[polygon[0][0],polygon[0][1],polygon[2][0],polygon[2][1]];else a.polygon=polygon}}draw()};

canvas.onpointerup=()=>{if(drag&&drag.kind!=='pan'){a.region_visible=true;a.hard_negative=false;a.human_verified=false;changed()}drag=null};canvas.onwheel=e=>{e.preventDefault();let p=pos(e),z=camera.z,f=Math.exp(-e.deltaY*.001);camera.z=Math.max(.02,Math.min(50,z*f));camera.x=p[0]-(p[0]-camera.x)*camera.z/z;camera.y=p[1]-(p[1]-camera.y)*camera.z/z;draw()};

for(let b of document.querySelectorAll('[data-tool]'))b.onclick=()=>{tool=b.dataset.tool;document.querySelectorAll('[data-tool]').forEach(x=>x.classList.toggle('active',x===b));poly=[];draw()};

function rotate(deg){if(!canEdit())return;snapshot();a.orientation=(a.orientation+deg+360)%360;changed();fit()}

$('#cw').onclick=()=>rotate(90);$('#ccw').onclick=()=>rotate(-90);$('#half').onclick=()=>rotate(180);$('#fit').onclick=fit;$('#gray').onchange=draw;$('#contrast').oninput=draw;

$('#reset').onclick=()=>{if(!canEdit())return;snapshot();a.orientation=0;a.fine_angle=0;$('#gray').checked=false;$('#contrast').value=100;changed();fit()};$('#delete').onclick=()=>{if(canEdit()){snapshot();a.bbox=null;a.polygon=null;a.human_verified=false;changed()}};

$('#undo').onclick=()=>{if(!canEdit()||!undo.length)return;redo.push(clone(a));a=undo.pop();changed()};$('#redo').onclick=()=>{if(!canEdit()||!redo.length)return;undo.push(clone(a));a=redo.pop();changed()};

window.onkeydown=e=>{if(e.ctrlKey&&e.key.toLowerCase()==='z'&&!['INPUT','TEXTAREA'].includes(e.target.tagName)){e.preventDefault();$('#undo').click()}if(e.ctrlKey&&e.key.toLowerCase()==='y'){e.preventDefault();$('#redo').click()}};

$('#unlock').onclick=()=>{if(row?.annotation.human_verified&&confirm('Explicitly unlock and replace this verified record? Previous values remain in the audit history.')){replaceVerified=true;renderFields()}};

$('#save').onclick=()=>action(save);$('#prev').onclick=()=>action(()=>show(index-1));$('#next').onclick=()=>action(()=>show(index+1));$('#go').onclick=()=>action(()=>show(Number($('#jump').value)-1));$('#filter').onchange=()=>action(()=>show(0));$('#skip').onclick=()=>action(async()=>{if(!canEdit())return;snapshot();a.status='skipped';a.human_verified=false;await save();await show(index+1)});

$('#load').onclick=()=>action(async()=>{let result=await api('/api/load',{directory:$('#directory').value});$('#report').textContent=JSON.stringify(result,null,2);await refresh();await show(0)});$('#browse').onclick=()=>action(async()=>{$('#directory').value=(await api('/api/pick-directory',{})).directory});

function report(x){$('#report').textContent=JSON.stringify(x,null,2);msg('Operation complete; see dataset review report')}

$('#backup').onclick=()=>action(async()=>report(await api('/api/backup',{})));$('#duplicates').onclick=()=>action(async()=>report(await api('/api/duplicates',undefined,'GET')));$('#history').onclick=()=>action(async()=>{if(row)report(await api('/api/history/'+row.id,undefined,'GET'))});

$('#benchmark').onclick=()=>action(async()=>report(await api('/api/benchmark',{manifest:$('#benchmarkPath').value})));

$('#importLabels').onclick=()=>action(async()=>{await save();report(await api('/api/import-yolo',{labels_directory:$('#labelsPath').value,coordinate_space:$('#labelSpace').value,orientation:a.orientation,fine_angle:a.fine_angle}));let id=row.id;await refresh();await show(filtered().findIndex(r=>r.id===id))});

$('#propose').onclick=()=>action(async()=>{await save();let result=await api('/api/propose/'+row.id,{model_path:$('#modelPath').value,device:$('#device').value});row=result;a=clone(result.annotation);state.images[state.images.findIndex(x=>x.id===row.id)]=row;renderProposals();draw();msg('Proposals remain unverified. No detection does not mean hard negative.')});

$('#draftSplits').onclick=()=>action(async()=>{await save();report(await api('/api/splits',{reviewed:false}));await refresh()});$('#assignSplit').onclick=()=>action(async()=>{if(!row)return;await save();let assignments={};assignments[row.id]=$('#partition').value;report(await api('/api/splits',{assignments,reviewed:false}));await refresh()});

$('#finalSplits').onclick=()=>action(async()=>{await save();if(!$('#groupReview').checked)throw Error('Review grouping and check the explicit confirmation first');report(await api('/api/splits',{assignments:state.splits,reviewed:true,confirm_group_review:true}));await refresh()});$('#export').onclick=()=>action(async()=>{await save();report(await api('/api/export',{obb:$('#obb').checked}))});

new ResizeObserver(()=>{if(img)draw()}).observe(canvas.parentElement);

action(async()=>{await refresh();let prefs=state.preferences||{};if(!state.root&&prefs.dataset_directory)$('#directory').value=prefs.dataset_directory;$('#benchmarkPath').value=prefs.benchmark_manifest||'';$('#modelPath').value=prefs.detector_model_path||'';$('#device').value=prefs.device||'cpu';if(state.images.length){let list=filtered(),i=list.findIndex(r=>r.id===state.last_image);await show(i<0?0:i)}});

