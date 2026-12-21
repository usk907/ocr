// Node VM tests of actual canvas handlers. No browser packages or installation.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const elements=new Map();
const context2d=new Proxy({},{get:()=>()=>{}});
function element(){return {value:'all',checked:false,style:{},dataset:{},children:[],classList:{toggle(){}},
    getContext:()=>context2d,getBoundingClientRect:()=>({left:0,top:0,width:1000,height:600}),
    replaceChildren(){this.children=[]},append(x){this.children.push(x)},setPointerCapture(){},focus(){}}}
const document={querySelector:s=>{if(!elements.has(s))elements.set(s,element());return elements.get(s)},querySelectorAll:()=>[],createElement:()=>element()};
document.querySelector('#contrast').value=100;
const sandbox={document,window:{devicePixelRatio:1},ResizeObserver:class{observe(){}},console,
    fetch:async()=>({ok:true,json:async()=>({images:[],splits:{}})}),setTimeout:()=>0,clearTimeout:()=>{},confirm:()=>true,Image:class{},assert};
vm.createContext(sandbox);
const source=fs.readFileSync(require('path').join(__dirname,'../static/app.js'),'utf8');
vm.runInContext(source+`
row={id:'synthetic',w:1000,h:600,exif:6,version:0,annotation:{human_verified:false}};
a={orientation:90,fine_angle:12.5,bbox:null,polygon:null,proposals:[],status:'draft',human_verified:false};
camera={x:42,y:18,z:.7};matrices();
let originalPoint=[321,211],back=raw(screen(originalPoint));
assert(Math.abs(back[0]-321)<1e-8&&Math.abs(back[1]-211)<1e-8,'EXIF+rotation+zoom+pan round-trip');
row.exif=1;a.orientation=0;a.fine_angle=0;camera={x:0,y:0,z:1};matrices();tool='box';
canvas.onpointerdown({clientX:100,clientY:120,button:0,pointerId:1});
canvas.onpointermove({clientX:700,clientY:300});canvas.onpointerup();
assert(JSON.stringify(a.bbox)==='[100,120,700,300]','Draw raw source box');
$('#undo').onclick();assert(a.bbox===null,'Undo annotation');$('#redo').onclick();assert(a.bbox[2]===700,'Redo annotation');
tool='edit';canvas.onpointerdown({clientX:100,clientY:120,button:0,pointerId:1});
canvas.onpointermove({clientX:80,clientY:100});canvas.onpointerup();
assert(JSON.stringify(a.bbox)==='[80,100,700,300]','Resize corner');
canvas.onpointerdown({clientX:350,clientY:200,button:0,pointerId:1});canvas.onpointermove({clientX:370,clientY:220});canvas.onpointerup();
assert(JSON.stringify(a.bbox)==='[100,120,720,320]','Move region');
row.annotation.human_verified=true;replaceVerified=false;let snapshotBefore=JSON.stringify(a);canvas.onpointerdown({clientX:40,clientY:50,button:0,pointerId:1});
assert(JSON.stringify(a)===snapshotBefore,'Verified annotation protected');
console.log('Frontend canvas tests passed: coordinate round-trip, draw, undo, redo, resize, move, verified lock');
`,sandbox);
