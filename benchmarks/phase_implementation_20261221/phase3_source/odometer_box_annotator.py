"""Local odometer display box annotator with offline AI-assisted proposals.

GUI Usage:
    python odometer_box_annotator.py --images "C:\\path\\to\\images" --output odometer_annotations.json

Batch Usage (headless, resumable, duplicate-hash reuse, CSV/JSON report):
    python odometer_box_annotator.py --images "C:\\path\\to\\images" --output odometer_annotations.json --batch --limit 10

Mouse:
    Drag on empty canvas to draw a new rectangle.
    Drag inside the active box to move it, or drag any corner handle to resize it.

Keys (disabled while typing inside Rotation° box):
    A / Enter   Accept & approve/save box, then advance
    X / Delete  Reject current AI proposal (never deletes approved without confirm)
    S           Skip image (marks skipped if not approved), then advance
    P           Propose AI full-display box (saved as pending, never auto-approved)
    E           Reset unsaved edits back to saved/proposed box
    R           Rotate +1°
    Q           Rotate +90° CCW
    Left/Right  Previous / Next image
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageOps, ImageTk

from odometer_display_proposer import (
    EXTS,
    atomic_write_json,
    backup_annotation_file,
    find_local_ocr_models,
    forward_point,
    inverse_point,
    load_local_rapidocr,
    map_quad_to_original,
    propose_display_box,
    run_batch_proposals,
    sha256_file,
)

HANDLE_R = 6


class Annotator:
    def __init__(self, root: tk.Tk, image_dir: Path, output: Path, auto_propose: bool = False):
        self.root = root
        self.image_dir = image_dir
        self.output = output
        self.auto_propose = auto_propose
        self.paths = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
        if not self.paths:
            raise RuntimeError(f"No supported images found in {image_dir}")
        self.index = 0
        self.angle = 0
        self.original: Optional[Image.Image] = None
        self.preview: Optional[Image.Image] = None
        self.tk_image = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0

        # Active preview-space editing state
        self.preview_box: Optional[List[float]] = None
        self.box_dirty = False
        self.drag_mode: Optional[str] = None  # "draw" | "move" | "nw" | "ne" | "se" | "sw"
        self.drag_origin: Optional[Tuple[float, float]] = None
        self.drag_box_start: Optional[List[float]] = None

        # Lazy offline OCR engine (loaded only when P or auto-propose is triggered)
        self._ocr_engine = None
        self._model_info: Optional[Dict[str, Any]] = None
        self._backup_done = False

        self.version = 1
        self.annotations: Dict[str, Dict[str, Any]] = self._load_existing()
        self._build_ui()
        self.show_image()

    def _load_existing(self) -> Dict[str, Dict[str, Any]]:
        if self.output.exists():
            try:
                data = json.loads(self.output.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.version = int(data.get("version", 1))
                    return dict(data.get("annotations", {}))
            except Exception as e:
                messagebox.showwarning("Existing labels", f"Could not read saved labels; starting fresh.\n{e}")
        return {}

    def _ensure_backup_once(self) -> None:
        if not self._backup_done and self.output.exists():
            backup_path = backup_annotation_file(self.output)
            self._backup_done = True
            if backup_path:
                self.status.config(text=f"Backup created: {backup_path.name}")

    def _ensure_ocr(self) -> bool:
        if self._ocr_engine is not None:
            return True
        try:
            self._model_info = find_local_ocr_models()
            self._ocr_engine, self._model_info = load_local_rapidocr(self._model_info)
            return True
        except Exception as e:
            messagebox.showerror("OCR unavailable", f"Could not load local OCR model:\n{e}")
            return False

    def _build_ui(self) -> None:
        self.root.title("Odometer Display Box Annotator (AI-Assisted)")
        self.root.geometry("1180x840")

        bar = ttk.Frame(self.root, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="Choose image folder", command=self.choose_folder).pack(side="left", padx=3)
        ttk.Label(bar, text="Rotation°:").pack(side="left", padx=(8, 2))
        self.angle_var = tk.IntVar(value=0)
        self.angle_spin = tk.Spinbox(
            bar, from_=0, to=359, increment=1, width=6,
            textvariable=self.angle_var, command=self.on_angle_change,
        )
        self.angle_spin.pack(side="left", padx=3)
        self.angle_spin.bind("<KeyRelease>", lambda _e: self.on_angle_change())
        self.angle_spin.bind("<Return>", lambda _e: self.canvas.focus_set())
        ttk.Button(bar, text="Rotate +90° (Q)", command=self.rotate_90).pack(side="left", padx=3)
        ttk.Button(bar, text="Previous", command=lambda: self.move(-1)).pack(side="left", padx=3)
        ttk.Button(bar, text="Next", command=lambda: self.move(1)).pack(side="left", padx=3)
        ttk.Button(bar, text="AI Propose (P)", command=self.propose_current).pack(side="left", padx=(10, 3))
        self.position = ttk.Label(bar)
        self.position.pack(side="right", padx=8)

        attrs = ttk.Frame(self.root, padding=(8, 0, 8, 6))
        attrs.pack(fill="x")
        ttk.Label(attrs, text="Meter type:").pack(side="left")
        self.meter = tk.StringVar(value="unknown")
        ttk.Combobox(attrs, textvariable=self.meter, values=["mechanical", "digital", "unknown"], state="readonly", width=14).pack(side="left", padx=6)
        ttk.Label(attrs, text="Lighting:").pack(side="left", padx=(16, 0))
        self.lighting = tk.StringVar(value="unclear")
        ttk.Combobox(attrs, textvariable=self.lighting, values=["day", "night", "unclear"], state="readonly", width=12).pack(side="left", padx=6)
        self.badge = ttk.Label(attrs, text="", font=("Segoe UI", 9, "bold"))
        self.badge.pack(side="right", padx=8)

        self.canvas = tk.Canvas(self.root, bg="#202124", cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=4)
        self.canvas.bind("<ButtonPress-1>", self.begin_interact)
        self.canvas.bind("<B1-Motion>", self.drag_interact)
        self.canvas.bind("<ButtonRelease-1>", self.end_interact)
        self.canvas.bind("<Configure>", lambda _e: self.render())

        foot = ttk.Frame(self.root, padding=8)
        foot.pack(fill="x")
        ttk.Button(foot, text="Accept & Save (A)", command=self.approve).pack(side="left", padx=3)
        ttk.Button(foot, text="Reject (X)", command=self.reject).pack(side="left", padx=3)
        ttk.Button(foot, text="Skip (S)", command=self.skip).pack(side="left", padx=3)
        ttk.Button(foot, text="Reset Edit (E)", command=self.reset_edit).pack(side="left", padx=3)
        ttk.Button(foot, text="Remove Label", command=self.remove_label).pack(side="left", padx=3)
        self.status = ttk.Label(foot, text="Keys: A accept, X reject, S skip, P propose, E reset, Q +90°, R +1°.")
        self.status.pack(side="left", padx=12)

        def bind_key(seq: str, fn) -> None:
            def handler(event):
                if event.widget is self.angle_spin:
                    return
                fn()
            self.root.bind(seq, handler)

        bind_key("<Key-a>", self.approve)
        bind_key("<Key-A>", self.approve)
        bind_key("<Return>", self.approve)
        bind_key("<Key-x>", self.reject)
        bind_key("<Key-X>", self.reject)
        bind_key("<Delete>", self.reject)
        bind_key("<Key-s>", self.skip)
        bind_key("<Key-S>", self.skip)
        bind_key("<Key-p>", self.propose_current)
        bind_key("<Key-P>", self.propose_current)
        bind_key("<Key-e>", self.reset_edit)
        bind_key("<Key-E>", self.reset_edit)
        bind_key("<Key-r>", self.rotate)
        bind_key("<Key-R>", self.rotate)
        bind_key("<Key-q>", self.rotate_90)
        bind_key("<Key-Q>", self.rotate_90)
        bind_key("<Left>", lambda: self.move(-1))
        bind_key("<Right>", lambda: self.move(1))

    def _current_key(self) -> str:
        return sha256_file(self.path)

    def _project_saved_to_preview(self, rec: Dict[str, Any]) -> Optional[List[float]]:
        """Project original-image quad_xy (preferred) or bbox_xyxy into current preview AABB."""
        if not self.original or not self.preview or not rec:
            return None
        w, h = self.original.size
        pw, ph = self.preview.size
        quad = rec.get("quad_xy")
        if isinstance(quad, list) and len(quad) == 4:
            pts = [forward_point(p[0], p[1], self.angle, w, h, pw, ph) for p in quad]
        elif isinstance(rec.get("bbox_xyxy"), list) and len(rec["bbox_xyxy"]) == 4:
            x1, y1, x2, y2 = rec["bbox_xyxy"]
            pts = [forward_point(ox, oy, self.angle, w, h, pw, ph) for ox, oy in [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]]
        else:
            return None
        return [
            max(0.0, min(float(pw), min(p[0] for p in pts))),
            max(0.0, min(float(ph), min(p[1] for p in pts))),
            max(0.0, min(float(pw), max(p[0] for p in pts))),
            max(0.0, min(float(ph), max(p[1] for p in pts))),
        ]

    def _project_saved_quad_canvas(self, rec: Dict[str, Any]) -> Optional[List[float]]:
        """Project original quad corners directly to flat canvas coords for exact polygon overlay."""
        if not self.original or not self.preview or not rec:
            return None
        w, h = self.original.size
        pw, ph = self.preview.size
        quad = rec.get("quad_xy")
        if not (isinstance(quad, list) and len(quad) == 4):
            return None
        flat: List[float] = []
        for p in quad:
            px, py = forward_point(p[0], p[1], self.angle, w, h, pw, ph)
            flat.extend([self.offset_x + px * self.scale, self.offset_y + py * self.scale])
        return flat

    def choose_folder(self) -> None:
        folder = filedialog.askdirectory(initialdir=str(self.image_dir))
        if folder:
            self.image_dir = Path(folder)
            self.paths = sorted(p for p in self.image_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
            self.index = 0
            if not self.paths:
                messagebox.showerror("No images", f"No supported images found in {folder}")
                return
            self.show_image()

    def show_image(self) -> None:
        self.drag_mode = None
        self.drag_origin = None
        self.preview_box = None
        self.box_dirty = False
        self.path = self.paths[self.index]
        with Image.open(self.path) as im:
            self.original = ImageOps.exif_transpose(im).convert("RGB").copy()
        key = self._current_key()
        old = self.annotations.get(key)
        if old:
            self.angle = int(old.get("rotation_degrees", 0)) % 360
            self.angle_var.set(self.angle)
            self.meter.set(old.get("meter_type", "unknown"))
            self.lighting.set(old.get("lighting", "unclear"))
        else:
            self.angle = 0
            self.angle_var.set(0)
            self.meter.set("unknown")
            self.lighting.set("unclear")
        self.render()
        self._update_status_labels(old)
        if self.auto_propose and old is None:
            self.root.after(10, self.propose_current)

    def _update_status_labels(self, rec: Optional[Dict[str, Any]]) -> None:
        self.position.config(text=f"{self.index + 1}/{len(self.paths)}  |  {self.path.name}  |  {self.angle}°")
        if not rec:
            self.badge.config(text="UNLABELED", foreground="#666666")
            self.status.config(text="Press P for AI proposal or drag to draw a full-display box.")
            return
        st = rec.get("status", "approved" if rec.get("approved") else "pending")
        conf = rec.get("confidence")
        clue = rec.get("ocr_text_clue", "")
        reason = rec.get("failure_reason", "")
        if st == "approved" or rec.get("approved"):
            self.badge.config(text="APPROVED", foreground="#0a8a3a")
            self.status.config(text=f"Approved box {rec.get('bbox_xyxy')} (drag/edit or press Right).")
        elif st == "pending":
            c_txt = f"{float(conf):.2f}" if isinstance(conf, (int, float)) else "?"
            wheel_tag = " +decimal wheel" if rec.get("includes_fractional_wheel") else ""
            self.badge.config(text=f"PENDING AI  conf={c_txt}", foreground="#b26a00")
            self.status.config(text=f"Pending AI proposal clue='{clue}'{wheel_tag}. A accept, drag to edit, X reject, S skip.")
        elif st == "needs_manual_box":
            self.badge.config(text="NEEDS MANUAL BOX", foreground="#c62828")
            self.status.config(text=f"Needs manual box ({reason or 'no reliable box'}). Drag to draw box.")
        elif st == "rejected":
            self.badge.config(text="REJECTED", foreground="#c62828")
            self.status.config(text="Proposal rejected. Drag to draw manually or press P to re-propose.")
        elif st == "skipped":
            self.badge.config(text="SKIPPED", foreground="#555555")
            self.status.config(text="Skipped. Press P for AI proposal or drag to draw manually.")
        else:
            self.badge.config(text=str(st).upper(), foreground="#555555")
            self.status.config(text="Draw or press P for AI proposal.")

    def on_angle_change(self) -> None:
        try:
            value = int(float(self.angle_var.get()))
        except (ValueError, tk.TclError):
            return
        value = max(0, min(359, value))
        if value == self.angle:
            return
        # If user had an unsaved edit, preserve its original-image coordinates across rotation.
        preserved_orig = self._draft_to_original() if self.box_dirty and self.preview_box else None
        self.angle = value
        self.preview_box = None
        self.render()
        if preserved_orig:
            orig_quad, orig_bbox = preserved_orig
            self.preview_box = self._project_saved_to_preview({"quad_xy": orig_quad, "bbox_xyxy": orig_bbox})
            self.box_dirty = True
            self._draw_overlay()
        self.position.config(text=f"{self.index + 1}/{len(self.paths)}  |  {self.path.name}  |  {self.angle}°")

    def rotate(self) -> None:
        self.angle_var.set((self.angle + 1) % 360)
        self.on_angle_change()

    def rotate_90(self) -> None:
        self.angle_var.set((self.angle + 90) % 360)
        self.on_angle_change()

    def render(self) -> None:
        if self.original is None:
            return
        self.preview = self.original.rotate(self.angle, expand=True)
        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())
        pw, ph = self.preview.size
        self.scale = min((cw - 20) / pw, (ch - 20) / ph, 1.0)
        disp = self.preview.resize((max(1, round(pw * self.scale)), max(1, round(ph * self.scale))))
        self.tk_image = ImageTk.PhotoImage(disp)
        self.offset_x = (cw - disp.width) // 2
        self.offset_y = (ch - disp.height) // 2
        self.canvas.delete("all")
        self.canvas.create_image(self.offset_x, self.offset_y, image=self.tk_image, anchor="nw")
        self._draw_overlay()

    def _draw_overlay(self) -> None:
        self.canvas.delete("overlay")
        rec = self.annotations.get(self._current_key())
        st = (rec or {}).get("status", "approved" if (rec or {}).get("approved") else "")

        if self.box_dirty and self.preview_box:
            pb = self.preview_box
            color = "#ff3030"
            dash = ()
            label = "EDITED [UNSAVED]"
            self._paint_rect_and_handles(pb, color, dash, label)
            return

        if rec and rec.get("bbox_xyxy"):
            color = "#00ff66" if (st == "approved" or rec.get("approved")) else "#ffb300"
            dash = () if color == "#00ff66" else (8, 4)
            conf = rec.get("confidence")
            if color == "#00ff66":
                label = "APPROVED"
            else:
                c_txt = f" {float(conf):.2f}" if isinstance(conf, (int, float)) else ""
                label = f"AI PENDING{c_txt}"
            poly = self._project_saved_quad_canvas(rec)
            pb = self._project_saved_to_preview(rec)
            if poly:
                self.canvas.create_polygon(poly, outline=color, fill="", width=3, dash=dash, tags="overlay")
            if pb:
                if not poly:
                    self._paint_rect_and_handles(pb, color, dash, label)
                else:
                    # Subtle handle box for easy editing on rotated quad
                    x1 = self.offset_x + pb[0] * self.scale
                    y1 = self.offset_y + pb[1] * self.scale
                    x2 = self.offset_x + pb[2] * self.scale
                    y2 = self.offset_y + pb[3] * self.scale
                    for hx, hy in [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]:
                        self.canvas.create_oval(hx - HANDLE_R, hy - HANDLE_R, hx + HANDLE_R, hy + HANDLE_R, fill="#ffffff", outline=color, width=2, tags="overlay")
                    self.canvas.create_text(x1 + 4, max(14, y1 - 10), text=label, fill=color, anchor="sw", font=("Segoe UI", 10, "bold"), tags="overlay")
            return

        if rec and st in ("needs_manual_box", "rejected", "skipped"):
            banner_color = "#ff5252" if st in ("needs_manual_box", "rejected") else "#b0bec5"
            text = (
                f"NEEDS MANUAL BOX ({rec.get('failure_reason') or 'unreliable'})"
                if st == "needs_manual_box"
                else st.upper()
            )
            self.canvas.create_text(18, 22, text=text, fill=banner_color, anchor="nw", font=("Segoe UI", 12, "bold"), tags="overlay")

    def _paint_rect_and_handles(self, pb: List[float], color: str, dash: Tuple[int, ...], label: str) -> None:
        x1 = self.offset_x + pb[0] * self.scale
        y1 = self.offset_y + pb[1] * self.scale
        x2 = self.offset_x + pb[2] * self.scale
        y2 = self.offset_y + pb[3] * self.scale
        self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3, dash=dash, tags="overlay")
        for hx, hy in [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]:
            self.canvas.create_oval(hx - HANDLE_R, hy - HANDLE_R, hx + HANDLE_R, hy + HANDLE_R, fill="#ffffff", outline=color, width=2, tags="overlay")
        self.canvas.create_text(x1 + 4, max(14, y1 - 10), text=label, fill=color, anchor="sw", font=("Segoe UI", 10, "bold"), tags="overlay")

    def _active_preview_box(self) -> Optional[List[float]]:
        if self.box_dirty and self.preview_box:
            return self.preview_box
        rec = self.annotations.get(self._current_key())
        return self._project_saved_to_preview(rec) if rec else None

    def canvas_to_preview(self, x: float, y: float) -> Tuple[float, float]:
        pw, ph = self.preview.size
        px = max(0.0, min(float(pw), (x - self.offset_x) / self.scale))
        py = max(0.0, min(float(ph), (y - self.offset_y) / self.scale))
        return px, py

    def _hit_test(self, cx: float, cy: float) -> str:
        pb = self._active_preview_box()
        if not pb:
            return "draw"
        x1 = self.offset_x + pb[0] * self.scale
        y1 = self.offset_y + pb[1] * self.scale
        x2 = self.offset_x + pb[2] * self.scale
        y2 = self.offset_y + pb[3] * self.scale
        tol = HANDLE_R + 5
        corners = [("nw", x1, y1), ("ne", x2, y1), ("se", x2, y2), ("sw", x1, y2)]
        for name, hx, hy in corners:
            if math.hypot(cx - hx, cy - hy) <= tol:
                return name
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return "move"
        return "draw"

    def begin_interact(self, e) -> None:
        if self.preview is None:
            return
        self.canvas.focus_set()
        mode = self._hit_test(e.x, e.y)
        self.drag_mode = mode
        self.drag_origin = self.canvas_to_preview(e.x, e.y)
        active = self._active_preview_box()
        if mode == "draw":
            px, py = self.drag_origin
            self.preview_box = [px, py, px, py]
            self.drag_box_start = None
        else:
            self.preview_box = list(active)
            self.drag_box_start = list(active)
        self.box_dirty = True

    def drag_interact(self, e) -> None:
        if self.drag_mode is None or self.drag_origin is None or self.preview_box is None:
            return
        px, py = self.canvas_to_preview(e.x, e.y)
        ox, oy = self.drag_origin
        pw, ph = self.preview.size
        if self.drag_mode == "draw":
            self.preview_box = [min(ox, px), min(oy, py), max(ox, px), max(oy, py)]
        elif self.drag_mode == "move" and self.drag_box_start is not None:
            sx1, sy1, sx2, sy2 = self.drag_box_start
            bw, bh = sx2 - sx1, sy2 - sy1
            nx1 = max(0.0, min(pw - bw, sx1 + (px - ox)))
            ny1 = max(0.0, min(ph - bh, sy1 + (py - oy)))
            self.preview_box = [nx1, ny1, nx1 + bw, ny1 + bh]
        elif self.drag_box_start is not None:
            x1, y1, x2, y2 = self.drag_box_start
            if "w" in self.drag_mode:
                x1 = px
            if "e" in self.drag_mode:
                x2 = px
            if "n" in self.drag_mode:
                y1 = py
            if "s" in self.drag_mode:
                y2 = py
            self.preview_box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        self._draw_overlay()

    def end_interact(self, e) -> None:
        if self.drag_mode is None:
            return
        self.drag_interact(e)
        if self.preview_box and (self.preview_box[2] - self.preview_box[0] < 4 or self.preview_box[3] - self.preview_box[1] < 4):
            self.preview_box = None
            self.box_dirty = False
        self.drag_mode = None
        self.drag_origin = None
        self.drag_box_start = None
        self._draw_overlay()

    def _draft_to_original(self) -> Optional[Tuple[List[List[float]], List[int]]]:
        if not self.preview_box or self.original is None or self.preview is None:
            return None
        b = self.preview_box
        w, h = self.original.size
        pw, ph = self.preview.size
        quad_prev = [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]
        return map_quad_to_original(quad_prev, self.angle, w, h, pw, ph)

    def current_original_box(self) -> Optional[List[int]]:
        """Return original-image bbox_xyxy from unsaved edit or active saved/proposed box."""
        if self.box_dirty and self.preview_box:
            res = self._draft_to_original()
            return res[1] if res else None
        rec = self.annotations.get(self._current_key())
        return rec.get("bbox_xyxy") if rec and rec.get("bbox_xyxy") else None

    def propose_current(self) -> None:
        if self.original is None:
            return
        key = self._current_key()
        existing = self.annotations.get(key)
        if existing and (existing.get("approved") or existing.get("status") == "approved"):
            if not messagebox.askyesno("Approved label exists", "Overwrite approved label with a new PENDING AI proposal?"):
                return
        if not self._ensure_ocr():
            return
        self.status.config(text="Running offline AI display-box proposal...")
        self.root.update_idletasks()
        rec = propose_display_box(
            self.original,
            preferred_angle=self.angle,
            engine=self._ocr_engine,
            model_info=self._model_info,
            image_path=self.path,
            image_sha256=key,
        )
        # Never auto-approve!
        rec["approved"] = False
        self._ensure_backup_once()
        self.annotations[key] = rec
        self.save()
        self.box_dirty = False
        self.preview_box = None
        if rec.get("status") == "pending":
            self.meter.set(rec.get("meter_type", "unknown"))
            self.lighting.set(rec.get("lighting", "unclear"))
        self.render()
        self._update_status_labels(rec)

    def approve(self) -> None:
        key = self._current_key()
        rec = dict(self.annotations.get(key) or {})
        w, h = self.original.size
        if self.box_dirty and self.preview_box:
            mapped = self._draft_to_original()
            if not mapped:
                messagebox.showinfo("Draw box", "Drag a valid rectangle around the full odometer display first.")
                return
            orig_quad, orig_box = mapped
            source = "human_edited_ai" if rec.get("source", "").startswith("ai_") else "human"
        elif rec.get("bbox_xyxy"):
            # Accept unedited saved/pending box verbatim with zero round-trip drift
            orig_box = rec["bbox_xyxy"]
            orig_quad = rec.get("quad_xy")
            source = "human_accepted_ai" if rec.get("source", "").startswith("ai_") else rec.get("source", "human")
        else:
            messagebox.showinfo("Draw box", "Press P for an AI proposal or drag to draw the full odometer display first.")
            return

        rec.update({
            "image": str(self.path.resolve()),
            "sha256": key,
            "width": w,
            "height": h,
            "bbox_xyxy": orig_box,
            "rotation_degrees": self.angle,
            "meter_type": self.meter.get(),
            "lighting": self.lighting.get(),
            "approved": True,
            "status": "approved",
            "source": source,
            "failure_reason": "",
        })
        if orig_quad is not None:
            rec["quad_xy"] = orig_quad
        self._ensure_backup_once()
        self.annotations[key] = rec
        self.save()
        self.box_dirty = False
        self.preview_box = None
        self.status.config(text=f"Saved approved box {orig_box}")
        self.move(1)

    def reject(self) -> None:
        key = self._current_key()
        existing = self.annotations.get(key)
        if existing and (existing.get("approved") or existing.get("status") == "approved"):
            if not messagebox.askyesno("Reject approved label", "Mark this currently approved label as rejected?"):
                return
        rec = dict(existing or {})
        w, h = self.original.size
        if rec.get("bbox_xyxy") and not rec.get("rejected_bbox_xyxy"):
            rec["rejected_bbox_xyxy"] = rec["bbox_xyxy"]
        rec.update({
            "image": str(self.path.resolve()),
            "sha256": key,
            "width": w,
            "height": h,
            "bbox_xyxy": None,
            "quad_xy": None,
            "rotation_degrees": self.angle,
            "meter_type": self.meter.get(),
            "lighting": self.lighting.get(),
            "approved": False,
            "status": "rejected",
        })
        self._ensure_backup_once()
        self.annotations[key] = rec
        self.save()
        self.box_dirty = False
        self.preview_box = None
        self.render()
        self._update_status_labels(rec)

    def skip(self) -> None:
        key = self._current_key()
        existing = self.annotations.get(key)
        # Never downgrade an existing approved annotation on Skip!
        if existing is None:
            w, h = self.original.size
            self._ensure_backup_once()
            self.annotations[key] = {
                "image": str(self.path.resolve()),
                "sha256": key,
                "width": w,
                "height": h,
                "bbox_xyxy": None,
                "quad_xy": None,
                "rotation_degrees": self.angle,
                "meter_type": self.meter.get(),
                "lighting": self.lighting.get(),
                "approved": False,
                "status": "skipped",
            }
            self.save()
        elif not existing.get("approved") and existing.get("status") not in ("approved", "pending", "needs_manual_box", "rejected"):
            existing["status"] = "skipped"
            self._ensure_backup_once()
            self.save()
        self.move(1)

    def reset_edit(self) -> None:
        self.box_dirty = False
        self.preview_box = None
        self.render()
        self._update_status_labels(self.annotations.get(self._current_key()))

    def remove_label(self) -> None:
        key = self._current_key()
        existing = self.annotations.get(key)
        if existing and (existing.get("approved") or existing.get("status") == "approved"):
            if not messagebox.askyesno("Remove approved label", "Delete this approved annotation?"):
                return
        self._ensure_backup_once()
        self.annotations.pop(key, None)
        self.save()
        self.box_dirty = False
        self.preview_box = None
        self.render()
        self._update_status_labels(None)

    def save(self) -> None:
        atomic_write_json(self.output, {"version": self.version, "annotations": self.annotations})

    def move(self, step: int) -> None:
        self.index = max(0, min(len(self.paths) - 1, self.index + step))
        self.show_image()


def main() -> None:
    ap = argparse.ArgumentParser(description="Local odometer display box annotator with AI-assisted proposals")
    ap.add_argument("--images", help="Folder containing images; scanned recursively")
    ap.add_argument("--output", default="odometer_annotations.json", help="Incremental JSON label file")
    ap.add_argument("--auto-propose", action="store_true", help="Auto-propose AI box when opening unlabeled images in GUI")
    ap.add_argument("--batch", action="store_true", help="Run headless resumable batch AI proposal mode")
    ap.add_argument("--limit", type=int, default=0, help="Process at most N newly unlabeled images in --batch mode")
    ap.add_argument("--report-dir", default=None, help="Directory for CSV/JSON batch proposal reports")
    ap.add_argument("--overlays-dir", default=None, help="Optional directory to save side-by-side review overlay JPEGs")
    ap.add_argument("--reprocess-pending", action="store_true", help="Re-run AI proposals on non-approved entries")
    ap.add_argument("--show-model", action="store_true", help="Print installed local PP-OCR version and model paths")
    args = ap.parse_args()

    if args.show_model:
        print(json.dumps(find_local_ocr_models(), indent=2))
        return

    if not args.images:
        ap.error("--images is required unless --show-model is passed")

    image_dir = Path(args.images)
    output_path = Path(args.output)
    paths = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    if not paths:
        raise RuntimeError(f"No supported images found in {image_dir}")

    if args.batch:
        info = find_local_ocr_models()
        print(f"Using local {info['engine']} {info['engine_version']} / {info['ocr_version']} (PP-OCRv5 available: {info['ppocr_v5_available']})")
        def _cb(idx: int, total: int, row: Dict[str, Any]) -> None:
            tag = "SKIP" if row["skipped_existing"] else ("REUSE" if row["reused_duplicate_hash"] else row["status"].upper())
            print(f"[{idx}/{total}] {Path(row['image']).name}: {tag} box={row['proposed_bbox_xyxy']} rot={row['proposed_rotation_degrees']} conf={row['confidence']} clue='{row['ocr_text_clue']}' reason={row['failure_reason']}")

        summary = run_batch_proposals(
            paths,
            output_path,
            report_dir=Path(args.report_dir) if args.report_dir else None,
            overlays_dir=Path(args.overlays_dir) if args.overlays_dir else None,
            limit=args.limit,
            reprocess_pending=args.reprocess_pending,
            model_info=info,
            progress_cb=_cb,
        )
        print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
        return

    root = tk.Tk()
    Annotator(root, image_dir, output_path, auto_propose=args.auto_propose)
    root.mainloop()


if __name__ == "__main__":
    main()
