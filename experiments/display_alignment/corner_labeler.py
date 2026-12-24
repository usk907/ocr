"""Human-only corner review. No production imports, model inference, or training."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Odometer_Annotation_Studio'))
from geometry import exif_matrix, load_raw, points, render, transform

NAMES = ['TL', 'TR', 'BR', 'BL']


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(q, w, h, matrix):
    q = np.asarray(q, float)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        return ['Exactly four finite corners required']
    errors = []
    if np.any(q < 0) or np.any(q[:, 0] > w) or np.any(q[:, 1] > h):
        errors.append('Corner outside original image')
    c = points(q, matrix).astype(np.float32)
    if not cv2.isContourConvex(c) or cv2.contourArea(c, oriented=True) <= 4:
        errors.append('Corners must form a clockwise convex TL/TR/BR/BL polygon in corrected preview')
    if not (c[:2, 1].mean() < c[2:, 1].mean() and
            c[[0, 3], 0].mean() < c[[1, 2], 0].mean() and c[1, 0] > c[0, 0]):
        errors.append('Corner order does not match corrected reading orientation')
    recovered = points(points(q, matrix), np.linalg.inv(matrix))
    if np.max(np.abs(recovered-q)) > 1e-7:
        errors.append('Transform round trip failed')
    return errors


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.parent / 'backups'
        backup.mkdir(exist_ok=True)
        shutil.copy2(path, backup / (path.stem + '_' + stamp() + path.suffix))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def locate(row, index):
    candidates = [Path(row['image'])] + index.get(Path(row['image']).name.lower(), [])
    for p in candidates:
        if p.is_file() and sha(p) == row['sha256']:
            return p.resolve()
    raise ValueError('Source image missing or hash mismatch: ' + row['image'])


def initialize(run):
    queue = run / 'relabel_queue.json'
    folder = run / 'corner_review'
    state_path = folder / 'annotations.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state['queue_sha256'] != sha(queue):
            raise ValueError('Queue changed; use a separate versioned run')
        return state_path, state
    index = {}
    for p in (ROOT / 'dataset').rglob('*'):
        if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'):
            index.setdefault(p.name.lower(), []).append(p)
    rows = json.loads(queue.read_text())
    items = []
    for i, row in enumerate(rows):
        p = locate(row, index)
        with Image.open(p) as image:
            w, h = image.size
            exif = int(image.getexif().get(274, 1))
        items.append({'image': str(p), 'source_sha256': row['sha256'], 'original_dimensions': [w, h],
                      'exif_orientation': exif, 'source_annotation': row,
                      'pilot': i < 10, 'corners_original': [], 'correction_angle_ccw': 0.,
                      'status': 'unlabeled', 'reviewer_approved': False, 'reviewer': ''})
    state = {'schema_version': 1, 'queue_sha256': sha(queue),
             'coordinate_frame': 'raw_file_pixel_edges_before_EXIF', 'corner_order': NAMES,
             'pilot_review_approved': False, 'items': items}
    write_json(state_path, state)
    return state_path, state


def check_item(item):
    if sha(item['image']) != item['source_sha256']:
        raise ValueError('Source hash changed')
    with Image.open(item['image']) as image:
        if list(image.size) != item['original_dimensions']:
            raise ValueError('Source dimensions changed')
    w, h = item['original_dimensions']
    return transform(w, h, item['exif_orientation'], 0, -item['correction_angle_ccw'])


def overlays(folder, item):
    matrix, _ = check_item(item)
    w, h = item['original_dimensions']
    errors = validate(item['corners_original'], w, h, matrix)
    if errors:
        raise ValueError('; '.join(errors))
    image = Image.fromarray(load_raw(item['image']))
    draw = ImageDraw.Draw(image)
    source = item['source_annotation']
    box = source['annotation'].get('bbox_xyxy', source['annotation'].get('bbox'))
    if box:
        x,y,x2,y2 = box
        b = np.array([[x,y],[x2,y],[x2,y2],[x,y2]],float)
        if source['coordinate_frame'] == 'EXIF-transposed':
            b = points(b, np.linalg.inv(exif_matrix(w,h,item['exif_orientation'])))
        draw.line([tuple(p) for p in b] + [tuple(b[0])], fill='orange', width=max(2,w//200))
    q = item['corners_original']
    draw.line([tuple(p) for p in q] + [tuple(q[0])], fill='lime', width=max(2, w//200))
    for name, (x, y) in zip(NAMES, q):
        draw.ellipse((x-4, y-4, x+4, y+4), fill='red')
        draw.text((x+5, y+5), name, fill='red', stroke_width=1, stroke_fill='white')
    dest = folder / 'overlays'
    dest.mkdir(exist_ok=True)
    prefix = item['source_sha256']
    image.save(dest / (prefix + '_original.png'))
    # Preserve semantic vertex identity. Never re-sort by image-space position.
    q = np.asarray(q, np.float32)
    cw = max(2, round(max(np.linalg.norm(q[1]-q[0]), np.linalg.norm(q[2]-q[3]))))
    ch = max(2, round(max(np.linalg.norm(q[3]-q[0]), np.linalg.norm(q[2]-q[1]))))
    target = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    edge_h = cv2.getPerspectiveTransform(q, target)
    plus = np.array([[1,0,.5],[0,1,.5],[0,0,1.]])
    minus = np.array([[1,0,-.5],[0,1,-.5],[0,0,1.]])
    crop = cv2.warpPerspective(load_raw(item['image']), minus @ edge_h @ plus, (cw, ch))
    Image.fromarray(crop).save(dest / (prefix + '_rectified.png'))


def report(state):
    result = {'pilot_review_approved': state['pilot_review_approved'],
              'counts': dict(Counter(i['status'] for i in state['items'])), 'invalid': []}
    for item in state['items']:
        if item['status'] in ('pending', 'approved'):
            try:
                matrix, _ = check_item(item)
                errors = validate(item['corners_original'], *item['original_dimensions'], matrix)
            except Exception as exc:
                errors = [str(exc)]
            if errors:
                result['invalid'].append({'image': item['image'], 'errors': errors})
    result['invalid_count'] = len(result['invalid'])
    return result


class Reviewer:
    def __init__(self, window, path, state):
        self.window, self.path, self.state = window, path, state
        self.index = 0
        window.title('Odometer corners — human review pilot')
        self.info = tk.StringVar()
        ttk.Label(window, textvariable=self.info).pack()
        ttk.Label(window, text='Rotate until readable. Click 1 TL → 2 TR → 3 BR → 4 BL. Orange = existing approved box.').pack()
        self.canvas = tk.Canvas(window, width=1100, height=700, bg='#222')
        self.canvas.pack()
        self.canvas.bind('<Button-1>', self.click)
        controls = ttk.Frame(window); controls.pack()
        ttk.Label(controls, text='Correction angle (CCW):').pack(side='left')
        self.angle = tk.StringVar(value='0')
        ttk.Entry(controls, textvariable=self.angle, width=12).pack(side='left')
        ttk.Button(controls, text='Apply rotation', command=self.rotate).pack(side='left')
        ttk.Label(controls, text='Reviewer:').pack(side='left')
        self.reviewer = tk.StringVar()
        ttk.Entry(controls, textvariable=self.reviewer, width=20).pack(side='left')
        bar = ttk.Frame(window); bar.pack()
        for text, action in [('Undo', self.undo), ('Reset', self.reset), ('Previous', lambda:self.move(-1)),
                             ('Next', lambda:self.move(1)), ('Skip', self.skip), ('Save pending', self.save),
                             ('Approve explicitly', self.approve), ('Approve pilot review / unlock queue', self.unlock)]:
            ttk.Button(bar, text=text, command=action).pack(side='left')
        window.protocol('WM_DELETE_WINDOW', self.close)
        self.load()

    def persist(self):
        write_json(self.path, self.state)
        write_json(self.path.parent/'report.json', report(self.state))

    def load(self):
        self.item = self.state['items'][self.index]
        self.q = [p[:] for p in self.item['corners_original']]
        self.angle.set(str(self.item['correction_angle_ccw']))
        self.dirty = False
        self.draw()

    def draw(self):
        try:
            angle = float(self.angle.get())
            if not np.isfinite(angle): raise ValueError('Angle must be finite')
            w,h = self.item['original_dimensions']
            self.matrix, size = transform(w,h,self.item['exif_orientation'],0,-angle)
            raw = load_raw(self.item['image'])
            if sha(self.item['image']) != self.item['source_sha256']: raise ValueError('Source hash changed')
            im = Image.fromarray(render(raw, self.matrix, size))
            im.thumbnail((1100,700))
            self.sx, self.sy = im.width/size[0], im.height/size[1]
            self.ox, self.oy = (1100-im.width)/2, (700-im.height)/2
            self.photo = ImageTk.PhotoImage(im)
            self.displayed_angle = angle
            self.canvas.delete('all')
            self.canvas.create_image(self.ox,self.oy,anchor='nw',image=self.photo)
            source = self.item['source_annotation']
            box = source['annotation'].get('bbox_xyxy',source['annotation'].get('bbox'))
            if box:
                x,y,x2,y2=box
                b=np.array([[x,y],[x2,y],[x2,y2],[x,y2]],float)
                if source['coordinate_frame']=='EXIF-transposed':
                    b=points(b,np.linalg.inv(exif_matrix(w,h,self.item['exif_orientation'])))
                self.polygon(b,'orange')
            if self.q:
                self.polygon(self.q,'lime', labels=True)
            self.info.set(f'{self.index+1}/{len(self.state["items"])} | {"PILOT" if self.item["pilot"] else "QUEUE"} | {Path(self.item["image"]).name} | {self.item["status"]} | next: {NAMES[len(self.q)] if len(self.q)<4 else "save pending"}')
        except Exception as exc:
            messagebox.showerror('Cannot render',str(exc))

    def polygon(self,q,color,labels=False):
        p=points(q,self.matrix)*[self.sx,self.sy]+[self.ox,self.oy]
        if len(p)>1:self.canvas.create_line(*np.vstack([p,p[:1]]).ravel().tolist(),fill=color,width=2)
        if labels:
            for i,(x,y) in enumerate(p):
                self.canvas.create_oval(x-4,y-4,x+4,y+4,fill=color)
                self.canvas.create_text(x+22,y-12,text=f'{i+1} {NAMES[i]}',fill='yellow')

    def click(self,event):
        if len(self.q)>=4:return
        try: entered=float(self.angle.get())
        except ValueError:
            messagebox.showinfo('Invalid angle','Enter a numeric angle and apply rotation.');return
        if entered != self.displayed_angle:
            messagebox.showinfo('Apply rotation','Apply the entered rotation before clicking.');return
        p=points([[(event.x-self.ox)/self.sx,(event.y-self.oy)/self.sy]],np.linalg.inv(self.matrix))[0]
        w,h=self.item['original_dimensions']
        if not (0<=p[0]<=w and 0<=p[1]<=h):return
        self.q.append(p.tolist());self.dirty=True;self.draw()

    def rotate(self):
        self.dirty=True;self.draw()

    def undo(self):
        if self.q:self.q.pop();self.dirty=True;self.draw()

    def reset(self):
        self.q=[];self.dirty=True;self.draw()

    def save(self):
        try:
            angle=float(self.angle.get())
            if not np.isfinite(angle):raise ValueError('Angle must be finite')
            if angle != self.displayed_angle:raise ValueError('Apply the entered rotation before saving')
            matrix,_=transform(*self.item['original_dimensions'],self.item['exif_orientation'],0,-angle)
            errors=validate(self.q,*self.item['original_dimensions'],matrix)
            if errors:raise ValueError('; '.join(errors))
            candidate={**self.item,'corners_original':[p[:] for p in self.q],
                       'correction_angle_ccw':angle,'status':'pending','reviewer_approved':False,
                       'reviewer':self.reviewer.get().strip(),'saved_at':stamp(),
                       'original_to_corrected_matrix':matrix.tolist()}
            overlays(self.path.parent,candidate)
            self.item.update(candidate)
            self.state['pilot_review_approved']=False if self.item['pilot'] else self.state['pilot_review_approved']
            self.persist();self.dirty=False;self.draw()
            return True
        except Exception as exc:messagebox.showerror('Invalid label',str(exc));return False

    def approve(self):
        if self.dirty or self.item['status']!='pending':
            messagebox.showinfo('Save first','Save pending before approving.');return
        if not self.reviewer.get().strip():
            messagebox.showinfo('Reviewer required','Enter the human reviewer name.');return
        if not messagebox.askyesno('Explicit human approval','Confirm complete display, readable rectification, and TL → TR → BR → BL identities. Approve this label?'):return
        try:overlays(self.path.parent,self.item)
        except Exception as exc:messagebox.showerror('Invalid label',str(exc));return
        self.item.update(status='approved',reviewer_approved=True,reviewer=self.reviewer.get().strip(),approved_at=stamp())
        self.persist();self.draw()

    def skip(self):
        if not messagebox.askyesno('Skip','Mark this image skipped and clear its approval?'):return
        self.item.update(status='skipped',reviewer_approved=False,reviewer=self.reviewer.get().strip())
        if self.item['pilot']:self.state['pilot_review_approved']=False
        self.persist();self.dirty=False;self.move(1)

    def unlock(self):
        pilot=[i for i in self.state['items'] if i['pilot']]
        if len(pilot)!=10 or any(i['status']!='approved' or not i['reviewer_approved'] for i in pilot) or report(self.state)['invalid_count']:
            messagebox.showinfo('Pilot incomplete','All 10 pilot images require valid explicitly approved corners. Replace skipped pilot samples through a new reviewed queue version.');return
        if not self.reviewer.get().strip():return
        if messagebox.askyesno('Pilot overlay review','Have you reviewed all 10 original overlays and rectified crops and approved the pilot?'):
            self.state.update(pilot_review_approved=True,pilot_reviewer=self.reviewer.get().strip(),pilot_approved_at=stamp());self.persist()

    def move(self,delta):
        if self.dirty and not messagebox.askyesno('Unsaved changes','Discard unsaved edits?'):return
        target=max(0,min(len(self.state['items'])-1,self.index+delta))
        if target>=10 and not self.state['pilot_review_approved']:
            messagebox.showinfo('Pilot review required','Complete and approve the 10-image pilot overlay review first.');return
        self.index=target;self.load()

    def close(self):
        if not self.dirty or messagebox.askyesno('Unsaved changes','Discard unsaved edits and close?'):self.window.destroy()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--report',action='store_true')
    args=parser.parse_args()
    path,state=initialize(args.run.resolve())
    if args.prepare or args.report:
        result=report(state);write_json(path.parent/'report.json',result)
        print(json.dumps({'annotations':str(path),**result},indent=2));return
    window=tk.Tk();Reviewer(window,path,state);window.mainloop()


if __name__=='__main__':main()
