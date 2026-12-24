"""Local human review of every detector result; SQLite is the durable audit source."""
import argparse
from collections import Counter
import csv
import getpass
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import tkinter as tk
from tkinter import ttk, messagebox
import feedback

import cv2
from PIL import Image, ImageDraw, ImageTk

DEFAULT = Path(__file__).resolve().parents[2] / 'dataset/train/auto_labels'


def now(): return datetime.now(timezone.utc).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def checked_box(box, width, height):
    if box is None or len(box)!=4 or not all(math.isfinite(float(v)) for v in box):
        raise ValueError('Draw a finite box with four coordinates')
    x,y,x2,y2=map(float,box)
    if not (0<=x<x2<=width and 0<=y<y2<=height):
        raise ValueError('Box must have positive area inside the image')
    return [x,y,x2,y2]


class ReviewStore:
    def __init__(self, run):
        self.run=run.resolve()
        self.folder=self.run/'reviewed'
        self.folder.mkdir(parents=True,exist_ok=True)
        self.report=json.loads((self.run/'report.json').read_text())
        self.rows=self.report['images']
        self.source=Path(json.loads((self.run/'config.json').read_text())['source']).resolve()
        names=[r['image'] for r in self.rows]
        if len(set(names))!=len(names):raise ValueError('Duplicate source names in report')
        self.label_names={}
        for name in names:
            rel=Path(name)
            if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe report image path')
            lab=rel.with_suffix('.txt').as_posix()
            if lab.lower() in self.label_names:raise ValueError('Colliding output label names')
            self.label_names[lab.lower()]=name
        self.byname={r['image']:r for r in self.rows}
        dbpath=self.folder/'review.sqlite3'
        if dbpath.exists():
            backup=self.folder/'backups';backup.mkdir(exist_ok=True)
            with closing(sqlite3.connect(dbpath)) as src, closing(sqlite3.connect(backup/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.sqlite3'))) as dest:
                src.backup(dest)
        self.db=sqlite3.connect(dbpath)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
          CREATE TABLE IF NOT EXISTS decisions(image TEXT PRIMARY KEY,data TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY,at TEXT,image TEXT,before_json TEXT,after_json TEXT);''')
        fingerprint=sha(self.run/'report.json')
        old=self.db.execute("SELECT value FROM meta WHERE key='report_sha256'").fetchone()
        if old and old[0]!=fingerprint:raise ValueError('Prediction report changed; create a separate review version')
        with self.db:self.db.execute("INSERT OR IGNORE INTO meta VALUES ('report_sha256',?)",(fingerprint,))
        feedback.initialize(self.db,json.loads((self.run/'config.json').read_text()))
        self.export()

    def decisions(self):
        return {name:json.loads(data) for name,data in self.db.execute('SELECT image,data FROM decisions')}

    def legacy_reference(self, name):
        """Return a historical box only as an editable, unapproved review aid."""
        path=self.run/'legacy_reference_boxes.json'
        if not path.is_file():return None
        data=json.loads(path.read_text(encoding='utf-8'))
        item=data.get('references',{}).get(name)
        if item is None:return None
        row=self.byname.get(name)
        if row is None or item.get('source_sha256')!=row.get('sha256'):
            raise ValueError('Legacy reference image identity/hash mismatch: '+name)
        box=checked_box(item.get('bbox_xyxy'),*row['inference_dimensions'])
        return {**item,'bbox_xyxy':box}

    def counts(self):
        values=list(self.decisions().values());c=Counter(d['status'] for d in values)
        return {'total':len(self.rows),'reviewed':len(values),'approved':c['approved'],
                'corrected':c['corrected'],'uncertain':c['uncertain'],'no_display':c['no_display'],
                'skipped':c['skipped'],
                'remaining':len(self.rows)-len(values)}

    def image_path(self,row):
        p=(self.source/row['image']).resolve()
        if not p.is_relative_to(self.source):raise ValueError('Image path outside source')
        if sha(p)!=row['sha256']:raise ValueError('Original image hash changed')
        return p

    def load_image(self,row):
        p=self.image_path(row)
        frame=cv2.imread(str(p))
        if frame is None:raise ValueError('Cannot decode original image')
        h,w=frame.shape[:2]
        if [w,h]!=row['inference_dimensions']:raise ValueError('Decoded dimensions differ from predictions')
        return Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))

    def save(self,row,box,status,reviewer,note,confirmed=False):
        if not reviewer.strip():raise ValueError('Enter your reviewer name')
        self.image_path(row)
        if status not in ('approved','corrected','uncertain','no_display','skipped'):raise ValueError('Invalid review status')
        w,h=row['inference_dimensions']
        if status in ('approved','corrected'):
            box=checked_box(box,w,h)
            if not confirmed:raise ValueError('Confirm the box tightly encloses the odometer display window')
            unchanged=any(all(abs(a-b)<1e-6 for a,b in zip(box,d['xyxy'])) for d in row['detections'])
            status='approved' if unchanged else 'corrected'
        else:box=None
        decision={'image':row['image'],'source_sha256':row['sha256'],'dimensions':[w,h],
                  'coordinate_frame':'OpenCV EXIF-oriented pixel edges','class_id':0,
                  'class_name':'odometer_display','status':status,'final_box':box,
                  'original_predictions':self.byname[row['image']]['detections'],'original_status':self.byname[row['image']]['status'],
                  'candidate_predictions':row['detections'],'candidate_status':row['status'],
                  'model_version':row.get('prediction_version','initial'),
                  'checkpoint_sha256':row.get('checkpoint_sha256',json.loads((self.run/'config.json').read_text()).get('model_sha256')),
                  'image_path':str(self.image_path(row)),
                  'reviewer':reviewer.strip(),'note':note,'reviewed_at':now(),
                  'reviewer_approved':status in ('approved','corrected'),'boundary_confirmed':bool(confirmed) if box else False}
        previous=self.db.execute('SELECT data FROM decisions WHERE image=?',(row['image'],)).fetchone()
        data=json.dumps(decision)
        with self.db:
            self.db.execute('INSERT INTO audit(at,image,before_json,after_json) VALUES (?,?,?,?)',
                            (now(),row['image'],previous[0] if previous else None,data))
            self.db.execute('INSERT OR REPLACE INTO decisions VALUES (?,?)',(row['image'],data))
        self.export()
        return decision

    def write_derived(self,path,data):
        if path.exists() and path.read_bytes()==data:return
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            dest=self.folder/'backups'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/path.relative_to(self.folder)
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
        temp=path.with_suffix(path.suffix+'.tmp')
        with temp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)

    def export(self):
        decisions=self.decisions()
        labeldir=self.folder/'labels';labeldir.mkdir(exist_ok=True)
        expected=set()
        for name,d in decisions.items():
            if not d['reviewer_approved']:continue
            w,h=d['dimensions'];x,y,x2,y2=checked_box(d['final_box'],w,h)
            rel=Path(name).with_suffix('.txt');expected.add(rel.as_posix())
            text=f'0 {(x+x2)/(2*w):.12f} {(y+y2)/(2*h):.12f} {(x2-x)/w:.12f} {(y2-y)/h:.12f}\n'
            self.write_derived(labeldir/rel,text.encode())
        # Retracting approval removes the derived label only, with a recoverable copy.
        for lab in labeldir.rglob('*.txt'):
            if lab.relative_to(labeldir).as_posix() not in expected:
                dest=self.folder/'backups'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')/lab.relative_to(self.folder)
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(lab),str(dest))
        data={'counts':self.counts(),'images':[decisions.get(r['image'],{'image':r['image'],'status':'remaining',
              'original_predictions':r['detections'],'original_status':r['status']}) for r in self.rows]}
        self.write_derived(self.folder/'report.json',(json.dumps(data,indent=2)+'\n').encode())
        buf=io.StringIO(newline='');writer=csv.writer(buf)
        writer.writerow(['image','review_status','reviewer','final_box_xyxy','original_status','original_predictions','note'])
        for r in self.rows:
            d=decisions.get(r['image'],{})
            writer.writerow([r['image'],d.get('status','remaining'),d.get('reviewer',''),json.dumps(d.get('final_box')),
                             r['status'],json.dumps(r['detections']),d.get('note','')])
        self.write_derived(self.folder/'report.csv',buf.getvalue().encode())

    def last_index(self):
        row=self.db.execute("SELECT value FROM meta WHERE key='last_image'").fetchone()
        return next((i for i,r in enumerate(self.rows) if row and r['image']==row[0]),0)


class BoxReviewer:
    def __init__(self,root,store):
        self.root,self.store=root,store;self.index=store.last_index();self.zoom=1.;self.box=None
        self.dirty=False;self.undo=[];self.photo=None;self.crop_photo=None;self.mag_photo=None
        root.title('Odometer display box review');root.geometry(f'{min(1450,root.winfo_screenwidth()-40)}x{min(900,root.winfo_screenheight()-100)}')
        bar=ttk.Frame(root);bar.pack(fill='x')
        for label,fn in [('Previous [←]',lambda:self.move(-1)),('Next [→]',lambda:self.move(1)),
                         ('Next remaining [N]',self.next_remaining),('Fit [F]',self.fit),
                         ('Zoom +',lambda:self.set_zoom(self.zoom*1.25)),('Zoom −',lambda:self.set_zoom(self.zoom/1.25)),
                         ('Undo [Ctrl+Z]',self.undo_box),('New box [D]',self.clear)]:
            ttk.Button(bar,text=label,command=fn).pack(side='left')
        self.info=tk.StringVar();ttk.Label(root,textvariable=self.info,wraplength=1400).pack(fill='x')
        ttk.Label(root,text='Draw on empty image; drag inside green box to move; drag square corner handles to resize. Orange = detector suggestions.').pack(fill='x')
        # Keep the save controls above the expanding canvas, even on small screens.
        self.reviewer=tk.StringVar(value=getpass.getuser());self.note=tk.StringVar();self.confirm=tk.BooleanVar()
        review_bar=ttk.Frame(root,padding=(8,4));review_bar.pack(fill='x')
        ttk.Label(review_bar,text='Reviewer').pack(side='left');ttk.Entry(review_bar,textvariable=self.reviewer,width=18).pack(side='left',padx=4)
        ttk.Checkbutton(review_bar,text='Tight odometer box confirmed',variable=self.confirm).pack(side='left',padx=8)
        for label,fn in [('Save & approve [A]',lambda:self.save('approved')),
                         ('Uncertain [U]',lambda:self.save('uncertain')),('No display [X]',lambda:self.save('no_display')),
                         ('Skip [S]',lambda:self.save('skipped'))]:
            ttk.Button(review_bar,text=label,command=fn).pack(side='left',padx=3)
        note_bar=ttk.Frame(root,padding=(8,2));note_bar.pack(fill='x')
        ttk.Label(note_bar,text='Review note').pack(side='left');ttk.Entry(note_bar,textvariable=self.note).pack(side='left',fill='x',expand=True,padx=4)
        body=ttk.Frame(root);body.pack(fill='both',expand=True)
        left=ttk.Frame(body);left.pack(side='left',fill='both',expand=True)
        self.canvas=tk.Canvas(left,bg='#222',width=1000,height=680)
        xs=ttk.Scrollbar(left,orient='horizontal',command=self.canvas.xview)
        ys=ttk.Scrollbar(left,orient='vertical',command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=xs.set,yscrollcommand=ys.set)
        xs.pack(side='bottom',fill='x');ys.pack(side='right',fill='y');self.canvas.pack(fill='both',expand=True)
        side=ttk.Frame(body,width=340);side.pack(side='right',fill='y')
        ttk.Label(side,text='Predictions — select a candidate, then correct it').pack()
        self.candidates=tk.Listbox(side,width=48,height=7,exportselection=False);self.candidates.pack()
        self.candidates.bind('<<ListboxSelect>>',self.select_candidate)
        ttk.Label(side,text='Selected box crop').pack()
        self.empty_crop=tk.PhotoImage(width=320,height=190)
        self.empty_mag=tk.PhotoImage(width=320,height=240)
        self.crop=tk.Label(side,bg='#333',image=self.empty_crop);self.crop.pack()
        ttk.Label(side,text='Cursor magnifier (4× source pixels)').pack()
        self.mag=tk.Label(side,bg='#333',image=self.empty_mag);self.mag.pack()
        ttk.Label(side,text='All decisions require human review.\nNo confidence-based approval.\nMouse wheel: zoom; scrollbars: pan.').pack(pady=10)
        self.canvas.bind('<ButtonPress-1>',self.press);self.canvas.bind('<B1-Motion>',self.drag)
        self.canvas.bind('<ButtonRelease-1>',self.release);self.canvas.bind('<Motion>',self.magnify)
        self.canvas.bind('<MouseWheel>',lambda e:self.set_zoom(self.zoom*(1.2 if e.delta>0 else 1/1.2)))
        for key,fn in [('<Left>',lambda:self.move(-1)),('<Right>',lambda:self.move(1)),('n',self.next_remaining),
                       ('a',lambda:self.save('approved')),('u',lambda:self.save('uncertain')),('x',lambda:self.save('no_display')),
                       ('s',lambda:self.save('skipped')),
                       ('d',self.clear),('f',self.fit),('<Control-z>',self.undo_box)]:
            root.bind(key,lambda e,f=fn:self.shortcut(e,f))
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.update_idletasks();self.load()

    def shortcut(self,event,fn):
        if isinstance(event.widget,(tk.Entry,ttk.Entry,tk.Text)):return
        fn();return 'break'

    def load(self):
        self.row=feedback.candidate_row(self.store.db,self.store.rows[self.index])
        try:self.original=self.store.load_image(self.row)
        except Exception as exc:messagebox.showerror('Image error',str(exc));return
        decision=self.store.decisions().get(self.row['image'])
        legacy_reference=self.store.legacy_reference(self.row['image'])
        if decision:
            self.row.update(detections=decision.get('candidate_predictions',decision['original_predictions']),
                            prediction_version=decision.get('model_version','initial'),
                            checkpoint_sha256=decision.get('checkpoint_sha256'))
        self.box=list(decision['final_box']) if decision and decision['final_box'] else (
            list(legacy_reference['bbox_xyxy']) if legacy_reference else
            (list(self.row['detections'][0]['xyxy']) if self.row['detections'] else None))
        self.note.set(decision.get('note','') if decision else '')
        self.confirm.set(False);self.dirty=False;self.undo=[];self.zoom=1.
        self.candidates.delete(0,'end')
        for i,d in enumerate(self.row['detections']):self.candidates.insert('end',f"{i+1}: confidence {d['score']:.3f} | {d['xyxy']}")
        with self.store.db:self.store.db.execute("INSERT OR REPLACE INTO meta VALUES ('last_image',?)",(self.row['image'],))
        self.redraw()

    def redraw(self):
        # Resolve both records from the currently displayed image.  A historical
        # reference is only a visual aid; it is never a review decision.
        decision=self.store.decisions().get(self.row['image'])
        legacy_reference=self.store.legacy_reference(self.row['image'])
        w,h=self.original.size
        fit=min(max(100,self.canvas.winfo_width()-10)/w,max(100,self.canvas.winfo_height()-10)/h)
        width,height=max(1,round(w*fit*self.zoom)),max(1,round(h*fit*self.zoom))
        self.sx,self.sy=width/w,height/h
        image=self.original.resize((width,height),Image.Resampling.LANCZOS)
        self.photo=ImageTk.PhotoImage(image);self.canvas.delete('all')
        self.canvas.create_image(0,0,anchor='nw',image=self.photo)
        self.canvas.configure(scrollregion=(0,0,width,height))
        for i,d in enumerate(self.row['detections']):
            x,y,x2,y2=d['xyxy'];self.canvas.create_rectangle(x*self.sx,y*self.sy,x2*self.sx,y2*self.sy,outline='orange',width=2)
            self.canvas.create_text(x*self.sx+3,y*self.sy+3,anchor='nw',text=f"{i+1}: {d['score']:.3f}",fill='orange')
        self.draw_active();self.show_crop()
        saved=decision.get('status','remaining') if decision else 'remaining'
        counts=self.store.counts()
        model=feedback.active(self.store.db)
        metrics=model.get('metrics');quality=(f"holdout IoU {metrics['mean_iou']:.3f}, recall {metrics['recall_iou50']:.3f}, precision {metrics['precision_iou50']:.3f}, oversize {metrics['oversize_rate']:.3f}" if metrics else 'holdout: unavailable')
        if legacy_reference:
            source=legacy_reference.get('source_annotation') or 'legacy annotations'
            if decision:
                reference_note=(f"\nHistorical box reference from {source}; the reference itself is not a current approval. "
                                f"Current review decision: {decision.get('status','saved')}; verify the displayed boundary before changing it.")
            else:
                reference_note=(f"\nHistorical box reference from {source}; this is not a current approval. "
                                "Recheck and confirm the boundary before approving.")
        else:
            reference_note=''
        self.info.set(f"{self.index+1}/{len(self.store.rows)} | {self.row['image']} | {saved} | approved {counts['approved']} | corrected {counts['corrected']} | uncertain {counts['uncertain']} | no display {counts['no_display']} | skipped {counts['skipped']} | remaining {counts['remaining']}\nActive: {model['version']} | shown: {self.row.get('prediction_version','initial')} | {quality} | flags: {', '.join(self.row.get('review_flags',[]))}{reference_note}")

    def draw_active(self):
        self.canvas.delete('active')
        if not self.box:return
        x,y,x2,y2=self.box
        self.canvas.create_rectangle(x*self.sx,y*self.sy,x2*self.sx,y2*self.sy,outline='#00ff80',width=3,tags='active')
        for px,py in [(x,y),(x2,y),(x2,y2),(x,y2)]:
            self.canvas.create_rectangle(px*self.sx-5,py*self.sy-5,px*self.sx+5,py*self.sy+5,fill='#00ff80',tags='active')

    def show_crop(self):
        self.crop.configure(image=self.empty_crop,text='')
        if self.box and self.box[2]>self.box[0] and self.box[3]>self.box[1]:
            im=self.original.crop(tuple(self.box))
            if not im.width or not im.height:return
            im.thumbnail((320,190))
            if im.width and im.height:
                ratio=min(320/im.width,190/im.height,4)
                im=im.resize((max(1,int(im.width*ratio)),max(1,int(im.height*ratio))))
                self.crop_photo=ImageTk.PhotoImage(im);self.crop.configure(image=self.crop_photo,text='',width=320,height=190)

    def image_point(self,event):
        w,h=self.original.size
        return [max(0,min(w,self.canvas.canvasx(event.x)/self.sx)),max(0,min(h,self.canvas.canvasy(event.y)/self.sy))]

    def press(self,event):
        self.canvas.focus_set();self.start=self.image_point(event);self.start_box=self.box[:] if self.box else None
        self.undo.append(self.box[:] if self.box else None);self.mode='draw'
        x,y=self.start
        if self.box:
            l,t,r,b=self.box
            for index,(px,py) in enumerate([(l,t),(r,t),(r,b),(l,b)]):
                if abs(x-px)*self.sx<=10 and abs(y-py)*self.sy<=10:self.mode=index;break
            else:
                if l<=x<=r and t<=y<=b:self.mode='move'
        if self.mode=='draw':self.box=[x,y,x,y]

    def drag(self,event):
        x,y=self.image_point(event);sx,sy=self.start;w,h=self.original.size
        if self.mode=='draw':self.box=[min(sx,x),min(sy,y),max(sx,x),max(sy,y)]
        elif self.mode=='move':
            l,t,r,b=self.start_box;dx=max(-l,min(w-r,x-sx));dy=max(-t,min(h-b,y-sy))
            self.box=[l+dx,t+dy,r+dx,b+dy]
        else:
            l,t,r,b=self.start_box;opposite=[(r,b),(l,b),(l,t),(r,t)][self.mode];ox,oy=opposite
            self.box=[min(x,ox),min(y,oy),max(x,ox),max(y,oy)]
        self.dirty=True;self.confirm.set(False);self.draw_active();self.show_crop();self.magnify(event)

    def release(self,event):
        if hasattr(self,'mode'):self.drag(event)

    def magnify(self,event):
        x,y=self.image_point(event);left,top=x-40,y-30
        im=self.original.crop((left,top,x+40,y+30)).resize((320,240),Image.Resampling.NEAREST)
        draw=ImageDraw.Draw(im)
        if self.box:
            l,t,r,b=self.box;draw.rectangle(((l-left)*4,(t-top)*4,(r-left)*4,(b-top)*4),outline='#00ff80',width=2)
        draw.line((154,120,166,120),fill='red');draw.line((160,114,160,126),fill='red')
        self.mag_photo=ImageTk.PhotoImage(im);self.mag.configure(image=self.mag_photo,width=320,height=240)

    def select_candidate(self,event):
        selected=self.candidates.curselection()
        if not selected:return
        self.undo.append(self.box[:] if self.box else None)
        self.box=list(self.row['detections'][selected[0]]['xyxy']);self.dirty=True;self.confirm.set(False);self.draw_active();self.show_crop()

    def clear(self):
        self.undo.append(self.box[:] if self.box else None);self.box=None;self.dirty=True;self.confirm.set(False);self.draw_active();self.show_crop()

    def undo_box(self):
        if self.undo:self.box=self.undo.pop();self.dirty=True;self.confirm.set(False);self.draw_active();self.show_crop()

    def fit(self):self.set_zoom(1.)
    def set_zoom(self,value):self.zoom=max(.5,min(8.,value));self.redraw()

    def save(self,status):
        try:
            if status=='approved':
                checked_box(self.box,*self.original.size)
                if not self.confirm.get():
                    if not messagebox.askyesno('Approve box','Does this box tightly enclose the complete odometer reading window, excluding the speedometer, trip meter, gear and clock?',parent=self.root):return
                    self.confirm.set(True)
            if status in ('uncertain','no_display','skipped') and not messagebox.askyesno('Confirm decision',f"Save '{status}' without an approved box?"):return
            self.store.save(self.row,self.box,status,self.reviewer.get(),self.note.get(),self.confirm.get())
            self.dirty=False;self.move(1)
        except Exception as exc:messagebox.showerror('Cannot save review',str(exc))

    def move(self,delta):
        if self.dirty and not messagebox.askyesno('Unsaved draft','Discard the unsaved box draft?'):return
        self.index=max(0,min(len(self.store.rows)-1,self.index+delta));self.load()

    def next_remaining(self):
        decisions=self.store.decisions()
        target=next((i for i in list(range(self.index+1,len(self.store.rows)))+list(range(self.index+1)) if self.store.rows[i]['image'] not in decisions),None)
        if target is None:messagebox.showinfo('Complete','Every image has a saved review decision.');return
        self.move(target-self.index)

    def close(self):
        if self.dirty and not messagebox.askyesno('Unsaved draft','Discard the unsaved box draft and close?'):return
        self.store.db.close();self.root.destroy()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,default=DEFAULT)
    parser.add_argument('--report',action='store_true');parser.add_argument('--smoke-test',action='store_true')
    a=parser.parse_args();store=ReviewStore(a.run)
    if a.report:print(json.dumps(store.counts(),indent=2));store.db.close();return
    root=tk.Tk()
    if a.smoke_test:root.withdraw()
    app=BoxReviewer(root,store)
    if a.smoke_test:
        root.update();print('GUI opened:',root.title(),'image:',app.row['image']);app.close();return
    root.update()
    print('Review window opened:',root.title(),'| image:',app.row['image'],flush=True)
    root.mainloop()


if __name__=='__main__':main()
