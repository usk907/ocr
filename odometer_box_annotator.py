"""Local odometer display box annotator with smooth rotation & offline AI proposals.

GUI Usage:
    python odometer_box_annotator.py --images "C:\\path\\to\\images" --output odometer_annotations.json

Batch Usage (headless, resumable, duplicate-hash reuse, CSV/JSON report):
    python odometer_box_annotator.py --images "C:\\path\\to\\images" --output odometer_annotations.json --batch --limit 10

Mouse:
    Drag on empty canvas to draw a new rectangle.
    Drag inside the active box to move it, or drag any corner handle to resize it.

Rotation:
    Smooth 0°-359° slider updates preview live while dragging.
    Quick presets: 0°, 90°, 180°, 270°. Fine adjust: -5°, -1°, +1°, +5°.
    Box stays locked to original-image coordinates with zero drift while rotating.

Keys:
    A / Enter   Accept & approve/save box, then advance
    M           Mark unclear/cut-off image as needs manual review (no box guessed)
    X / Delete  Reject current AI proposal (confirms before touching approved)
    S           Skip image (never downgrades approved), then advance
    P           Propose AI full-display box (saved pending, never auto-approved)
    Z / Ctrl+Z  Undo last box or rotation change on current image
    E           Reset unsaved edits back to saved/proposed state
    R / Shift+R Fine-adjust +1° / -1°
    [ / ]       Fine-adjust -5° / +5°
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
    pil_rotated_size,
    propose_display_box,
    run_batch_proposals,
    sha256_file,
)

HANDLE_R = 6
RESAMPLE_LIVE = Image.Resampling.BILINEAR
RESAMPLE_FAST = Image.Resampling.NEAREST
DRAG_BASE_MAX_SIDE = 900
MANUAL_REVIEW_REASONS = (
    "unclear_or_blurry",
    "display_partly_cut_off",
    "glare_or_reflection",
    "possible_clock_only",
    "trip_only_no_odometer",
    "extreme_angle_manual_review",
    "no_reliable_display",
)


def _clone_quad(quad: Optional[List[List[float]]]) -> Optional[List[List[float]]]:
    if not quad:
        return None
    return [[float(p[0]), float(p[1])] for p in quad]


def _quad_to_clamped_xyxy(quad: List[List[float]], orig_w: int, orig_h: int) -> List[int]:
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    x1 = max(0, min(orig_w - 1, int(round(min(xs)))))
    y1 = max(0, min(orig_h - 1, int(round(min(ys)))))
    x2 = max(x1 + 1, min(orig_w, int(round(max(xs)))))
    y2 = max(y1 + 1, min(orig_h, int(round(max(ys)))))
    return [x1, y1, x2, y2]


def _bbox_to_quad(bbox: List[int]) -> List[List[float]]:
    x1, y1, x2, y2 = bbox
    return [[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]]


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
        self._drag_base: Optional[Image.Image] = None
        self.preview: Optional[Image.Image] = None
        self.preview_size: Tuple[int, int] = (1, 1)
        self.tk_image = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0

        # Canonical draft box stored in ORIGINAL-image coords so rotating never drifts or inflates.
        self.draft_quad_orig: Optional[List[List[float]]] = None
        self.draft_bbox_orig: Optional[List[int]] = None
        # Live preview-space rect only while actively dragging mouse button
        self.preview_box: Optional[List[float]] = None
        self.box_dirty = False
        self.drag_mode: Optional[str] = None  # "draw" | "move" | "nw" | "ne" | "se" | "sw"
        self.drag_origin: Optional[Tuple[float, float]] = None
        self.drag_box_start: Optional[List[float]] = None
        self._slider_dragging = False
        self._suppress_slider_cb = False
        self._undo_stack: List[Tuple[int, Optional[List[List[float]]], Optional[List[int]], bool]] = []
        self._pre_slider_snapshot: Optional[Tuple[int, Optional[List[List[float]]], Optional[List[int]], bool]] = None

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

    def _snapshot_state(self) -> Tuple[int, Optional[List[List[float]]], Optional[List[int]], bool]:
        return (
            self.angle,
            _clone_quad(self.draft_quad_orig),
            list(self.draft_bbox_orig) if self.draft_bbox_orig is not None else None,
            self.box_dirty,
        )

    def _push_undo(self, snap: Optional[Tuple[int, Optional[List[List[float]]], Optional[List[int]], bool]] = None) -> None:
        state = snap if snap is not None else self._snapshot_state()
        if self._undo_stack and self._undo_stack[-1] == state:
            return
        self._undo_stack.append(state)
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)

    def _build_ui(self) -> None:
        self.root.title("Odometer Display Box Annotator (Smooth Rotation + AI-Assisted)")
        self.root.geometry("1220x880")

        # Top navigation & AI bar
        top = ttk.Frame(self.root, padding=(8, 8, 8, 4))
        top.pack(fill="x")
        ttk.Button(top, text="Choose folder", command=self.choose_folder).pack(side="left", padx=2)
        ttk.Button(top, text="◀ Prev", command=lambda: self.move(-1)).pack(side="left", padx=(8, 2))
        ttk.Button(top, text="Next ▶", command=lambda: self.move(1)).pack(side="left", padx=2)
        ttk.Button(top, text="AI Propose (P)", command=self.propose_current).pack(side="left", padx=(10, 2))
        self.position = ttk.Label(top, font=("Segoe UI", 9, "bold"))
        self.position.pack(side="right", padx=8)

        # Rotation control bar: smooth 0°-359° slider + clear angle readout + presets + fine adjust
        rot_bar = ttk.Frame(self.root, padding=(8, 2, 8, 4))
        rot_bar.pack(fill="x")
        ttk.Label(rot_bar, text="Rotation:").pack(side="left")
        self.angle_var = tk.IntVar(value=0)
        self.angle_readout = ttk.Label(rot_bar, text="0°", width=5, anchor="e", font=("Segoe UI", 11, "bold"))
        self.angle_readout.pack(side="left", padx=(4, 6))
        self.angle_slider = tk.Scale(
            rot_bar,
            from_=0,
            to=359,
            resolution=1,
            orient="horizontal",
            showvalue=False,
            length=360,
            variable=self.angle_var,
            command=self._on_slider_move,
        )
        self.angle_slider.pack(side="left", fill="x", expand=True, padx=4)
        self.angle_slider.bind("<ButtonPress-1>", self._on_slider_press)
        self.angle_slider.bind("<ButtonRelease-1>", self._on_slider_release)

        for preset in (0, 90, 180, 270):
            ttk.Button(rot_bar, text=f"{preset}°", width=5, command=lambda a=preset: self.set_angle(a)).pack(side="left", padx=1)

        ttk.Separator(rot_bar, orient="vertical").pack(side="left", fill="y", padx=6, pady=2)
        for delta, lbl in ((-5, "-5°"), (-1, "-1°"), (1, "+1°"), (5, "+5°")):
            ttk.Button(rot_bar, text=lbl, width=4, command=lambda d=delta: self.adjust_angle(d)).pack(side="left", padx=1)

        # Attributes & review reason bar
        attrs = ttk.Frame(self.root, padding=(8, 2, 8, 4))
        attrs.pack(fill="x")
        ttk.Label(attrs, text="Meter type:").pack(side="left")
        self.meter = tk.StringVar(value="unknown")
        ttk.Combobox(attrs, textvariable=self.meter, values=["mechanical", "digital", "unknown"], state="readonly", width=13).pack(side="left", padx=5)
        ttk.Label(attrs, text="Lighting:").pack(side="left", padx=(10, 0))
        self.lighting = tk.StringVar(value="unclear")
        ttk.Combobox(attrs, textvariable=self.lighting, values=["day", "night", "unclear"], state="readonly", width=10).pack(side="left", padx=5)
        ttk.Label(attrs, text="Manual reason:").pack(side="left", padx=(10, 0))
        self.manual_reason = tk.StringVar(value=MANUAL_REVIEW_REASONS[0])
        ttk.Combobox(attrs, textvariable=self.manual_reason, values=list(MANUAL_REVIEW_REASONS), state="readonly", width=26).pack(side="left", padx=5)
        self.badge = ttk.Label(attrs, text="", font=("Segoe UI", 9, "bold"))
        self.badge.pack(side="right", padx=8)

        # Image canvas
        self.canvas = tk.Canvas(self.root, bg="#202124", cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=4)
        self.canvas.bind("<ButtonPress-1>", self.begin_interact)
        self.canvas.bind("<B1-Motion>", self.drag_interact)
        self.canvas.bind("<ButtonRelease-1>", self.end_interact)
        self.canvas.bind("<Configure>", lambda _e: self.render())

        # Footer action bar
        foot = ttk.Frame(self.root, padding=(8, 4, 8, 8))
        foot.pack(fill="x")
        ttk.Button(foot, text="Approve & Save (A)", command=self.approve).pack(side="left", padx=2)
        ttk.Button(foot, text="Manual Review (M)", command=self.mark_manual_review).pack(side="left", padx=2)
        ttk.Button(foot, text="Reject (X)", command=self.reject).pack(side="left", padx=2)
        ttk.Button(foot, text="Skip (S)", command=self.skip).pack(side="left", padx=2)
        ttk.Button(foot, text="Undo (Z)", command=self.undo).pack(side="left", padx=(8, 2))
        ttk.Button(foot, text="Reset (E)", command=self.reset_edit).pack(side="left", padx=2)
        ttk.Button(foot, text="Remove", command=self.remove_label).pack(side="left", padx=2)
        self.status = ttk.Label(foot, text="Drag slider to straighten; drag canvas to draw/move/resize box.")
        self.status.pack(side="left", padx=10)

        def bind_key(seq: str, fn) -> None:
            def handler(event):
                if isinstance(event.widget, (ttk.Combobox, tk.Entry)):
                    return
                fn()
            self.root.bind(seq, handler)

        bind_key("<Key-a>", self.approve)
        bind_key("<Key-A>", self.approve)
        bind_key("<Return>", self.approve)
        bind_key("<Key-m>", self.mark_manual_review)
        bind_key("<Key-M>", self.mark_manual_review)
        bind_key("<Key-x>", self.reject)
        bind_key("<Key-X>", self.reject)
        bind_key("<Delete>", self.reject)
        bind_key("<Key-s>", self.skip)
        bind_key("<Key-S>", self.skip)
        bind_key("<Key-p>", self.propose_current)
        bind_key("<Key-P>", self.propose_current)
        bind_key("<Key-z>", self.undo)
        bind_key("<Key-Z>", self.undo)
        bind_key("<Control-z>", self.undo)
        bind_key("<Control-Z>", self.undo)
        bind_key("<Key-e>", self.reset_edit)
        bind_key("<Key-E>", self.reset_edit)
        bind_key("<Key-r>", lambda: self.adjust_angle(1))
        bind_key("<Key-R>", lambda: self.adjust_angle(-1))
        bind_key("<bracketleft>", lambda: self.adjust_angle(-5))
        bind_key("<bracketright>", lambda: self.adjust_angle(5))
        bind_key("<Key-q>", lambda: self.adjust_angle(90))
        bind_key("<Key-Q>", lambda: self.adjust_angle(90))
        bind_key("<Left>", lambda: self.move(-1))
        bind_key("<Right>", lambda: self.move(1))

    def _current_key(self) -> str:
        return sha256_file(self.path)

    def _set_angle_ui(self, angle: int) -> None:
        self.angle = int(angle) % 360
        self._suppress_slider_cb = True
        try:
            self.angle_var.set(self.angle)
        finally:
            self._suppress_slider_cb = False
        self.angle_readout.config(text=f"{self.angle}°")
        self.position.config(text=f"{self.index + 1}/{len(self.paths)}  |  {self.path.name}  |  {self.angle}°")

    def _on_slider_press(self, _event=None) -> None:
        self._slider_dragging = True
        self._pre_slider_snapshot = self._snapshot_state()

    def _on_slider_move(self, value: str) -> None:
        if self._suppress_slider_cb:
            return
        try:
            new_angle = max(0, min(359, int(round(float(value)))))
        except (ValueError, TypeError):
            return
        if new_angle == self.angle:
            return
        self.angle = new_angle
        self.angle_readout.config(text=f"{self.angle}°")
        self.position.config(text=f"{self.index + 1}/{len(self.paths)}  |  {self.path.name}  |  {self.angle}°")
        self.render(fast=self._slider_dragging)

    def _on_slider_release(self, _event=None) -> None:
        self._slider_dragging = False
        if self._pre_slider_snapshot is not None and self._pre_slider_snapshot[0] != self.angle:
            self._push_undo(self._pre_slider_snapshot)
        self._pre_slider_snapshot = None
        # Final crisp render at exact selected angle; return focus so Left/Right navigate images.
        self.render(fast=False)
        self.canvas.focus_set()

    def set_angle(self, angle: int, record_undo: bool = True) -> None:
        target = int(angle) % 360
        if target == self.angle:
            return
        if record_undo:
            self._push_undo()
        self._set_angle_ui(target)
        self.render(fast=False)

    def adjust_angle(self, delta: int) -> None:
        self.set_angle((self.angle + int(delta)) % 360, record_undo=True)

    def rotate(self) -> None:
        self.adjust_angle(1)

    def rotate_90(self) -> None:
        self.adjust_angle(90)

    def _active_orig_quad_and_box(self) -> Tuple[Optional[List[List[float]]], Optional[List[int]]]:
        """Return canonical original-image quad & bbox (draft if edited, else saved/proposed)."""
        if self.box_dirty and self.draft_quad_orig is not None:
            return self.draft_quad_orig, self.draft_bbox_orig
        rec = self.annotations.get(self._current_key())
        if not rec:
            return None, None
        quad = rec.get("quad_xy")
        box = rec.get("bbox_xyxy")
        if isinstance(quad, list) and len(quad) == 4:
            return _clone_quad(quad), list(box) if isinstance(box, list) and len(box) == 4 else None
        if isinstance(box, list) and len(box) == 4:
            return _bbox_to_quad(box), list(box)
        return None, None

    def _project_quad_to_preview_pts(self, orig_quad: List[List[float]]) -> List[Tuple[float, float]]:
        w, h = self.original.size
        pw, ph = self.preview_size
        return [forward_point(p[0], p[1], self.angle, w, h, pw, ph) for p in orig_quad]

    def _project_quad_to_preview_aabb(self, orig_quad: List[List[float]]) -> List[float]:
        pw, ph = self.preview_size
        pts = self._project_quad_to_preview_pts(orig_quad)
        return [
            max(0.0, min(float(pw), min(p[0] for p in pts))),
            max(0.0, min(float(ph), min(p[1] for p in pts))),
            max(0.0, min(float(pw), max(p[0] for p in pts))),
            max(0.0, min(float(ph), max(p[1] for p in pts))),
        ]

    def _project_saved_to_preview(self, rec: Dict[str, Any]) -> Optional[List[float]]:
        if not self.original or not rec:
            return None
        quad = rec.get("quad_xy")
        if isinstance(quad, list) and len(quad) == 4:
            return self._project_quad_to_preview_aabb(quad)
        if isinstance(rec.get("bbox_xyxy"), list) and len(rec["bbox_xyxy"]) == 4:
            return self._project_quad_to_preview_aabb(_bbox_to_quad(rec["bbox_xyxy"]))
        return None

    def _project_quad_to_canvas_flat(self, orig_quad: List[List[float]]) -> List[float]:
        pts = self._project_quad_to_preview_pts(orig_quad)
        flat: List[float] = []
        for px, py in pts:
            flat.extend([self.offset_x + px * self.scale, self.offset_y + py * self.scale])
        return flat

    def _is_axis_aligned_in_preview(self, orig_quad: List[List[float]], tol: float = 0.75) -> bool:
        pts = self._project_quad_to_preview_pts(orig_quad)
        if len(pts) != 4:
            return False
        dx_top = abs(pts[1][1] - pts[0][1])
        dx_bot = abs(pts[2][1] - pts[3][1])
        dy_l = abs(pts[3][0] - pts[0][0])
        dy_r = abs(pts[2][0] - pts[1][0])
        return max(dx_top, dx_bot, dy_l, dy_r) <= tol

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
        self.drag_box_start = None
        self.preview_box = None
        self.draft_quad_orig = None
        self.draft_bbox_orig = None
        self.box_dirty = False
        self._undo_stack.clear()
        self._pre_slider_snapshot = None

        self.path = self.paths[self.index]
        with Image.open(self.path) as im:
            self.original = ImageOps.exif_transpose(im).convert("RGB").copy()
        # Downscaled proxy for lag-free live dragging on slider
        ow, oh = self.original.size
        m = max(ow, oh)
        if m > DRAG_BASE_MAX_SIDE:
            sc = DRAG_BASE_MAX_SIDE / float(m)
            self._drag_base = self.original.resize((max(1, round(ow * sc)), max(1, round(oh * sc))), RESAMPLE_LIVE)
        else:
            self._drag_base = self.original

        key = self._current_key()
        old = self.annotations.get(key)
        if old:
            self._set_angle_ui(int(old.get("rotation_degrees", 0)) % 360)
            self.meter.set(old.get("meter_type", "unknown"))
            self.lighting.set(old.get("lighting", "unclear"))
            if old.get("failure_reason") in MANUAL_REVIEW_REASONS:
                self.manual_reason.set(old["failure_reason"])
        else:
            self._set_angle_ui(0)
            self.meter.set("unknown")
            self.lighting.set("unclear")
        self.render(fast=False)
        self._update_status_labels(old)
        if self.auto_propose and old is None:
            self.root.after(10, self.propose_current)

    def _update_status_labels(self, rec: Optional[Dict[str, Any]]) -> None:
        self.position.config(text=f"{self.index + 1}/{len(self.paths)}  |  {self.path.name}  |  {self.angle}°")
        if not rec:
            self.badge.config(text="UNLABELED", foreground="#666666")
            self.status.config(text="Drag slider to straighten, P for AI proposal, or drag canvas to draw box.")
            return
        st = rec.get("status", "approved" if rec.get("approved") else "pending")
        conf = rec.get("confidence")
        clue = rec.get("ocr_text_clue", "")
        reason = rec.get("failure_reason", "")
        if st == "approved" or rec.get("approved"):
            self.badge.config(text="APPROVED", foreground="#0a8a3a")
            self.status.config(text=f"Approved box {rec.get('bbox_xyxy')} at {rec.get('rotation_degrees', 0)}°.")
        elif st == "pending":
            c_txt = f"{float(conf):.2f}" if isinstance(conf, (int, float)) else "?"
            wheel_tag = " +decimal wheel" if rec.get("includes_fractional_wheel") else ""
            self.badge.config(text=f"PENDING AI  conf={c_txt}", foreground="#b26a00")
            self.status.config(text=f"Pending AI clue='{clue}'{wheel_tag}. A approve, drag to edit, M manual review, X reject.")
        elif st == "needs_manual_box":
            self.badge.config(text="NEEDS MANUAL REVIEW", foreground="#c62828")
            self.status.config(text=f"Manual review ({reason or 'unclear'}). Draw box to approve or S to skip.")
        elif st == "rejected":
            self.badge.config(text="REJECTED", foreground="#c62828")
            self.status.config(text="Rejected. Draw manually, press P to re-propose, or M for manual review.")
        elif st == "skipped":
            self.badge.config(text="SKIPPED", foreground="#555555")
            self.status.config(text="Skipped. Drag slider/box or press P for AI proposal.")
        else:
            self.badge.config(text=str(st).upper(), foreground="#555555")
            self.status.config(text="Draw or press P for AI proposal.")

    def render(self, fast: bool = False) -> None:
        if self.original is None:
            return
        ow, oh = self.original.size
        pw, ph = pil_rotated_size(ow, oh, self.angle)
        self.preview_size = (pw, ph)

        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())
        self.scale = min((cw - 20) / pw, (ch - 20) / ph, 1.0)
        disp_w = max(1, round(pw * self.scale))
        disp_h = max(1, round(ph * self.scale))

        if fast and self._drag_base is not None:
            rot = self._drag_base.rotate(self.angle, resample=RESAMPLE_FAST, expand=True)
            self.preview = None
            disp = rot.resize((disp_w, disp_h), RESAMPLE_FAST)
        else:
            self.preview = self.original.rotate(self.angle, resample=RESAMPLE_LIVE, expand=True)
            pw, ph = self.preview.size
            self.preview_size = (pw, ph)
            self.scale = min((cw - 20) / pw, (ch - 20) / ph, 1.0)
            disp_w = max(1, round(pw * self.scale))
            disp_h = max(1, round(ph * self.scale))
            disp = self.preview.resize((disp_w, disp_h), RESAMPLE_LIVE)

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

        # Active mouse-drag rubber-band box
        if self.drag_mode is not None and self.preview_box is not None:
            self._paint_rect_and_handles(self.preview_box, "#ff3030", (), "EDITING")
            return

        # Canonical edited draft (stays exact polygon across any rotation — ZERO drift!)
        if self.box_dirty and self.draft_quad_orig is not None:
            self._paint_orig_quad(self.draft_quad_orig, "#ff3030", (), "EDITED [UNSAVED]")
            return

        if rec and (rec.get("quad_xy") or rec.get("bbox_xyxy")):
            is_appr = st == "approved" or bool(rec.get("approved"))
            color = "#00ff66" if is_appr else "#ffb300"
            dash = () if is_appr else (8, 4)
            conf = rec.get("confidence")
            if is_appr:
                label = "APPROVED"
            else:
                c_txt = f" {float(conf):.2f}" if isinstance(conf, (int, float)) else ""
                label = f"AI PENDING{c_txt}"
            orig_quad = rec.get("quad_xy") if isinstance(rec.get("quad_xy"), list) and len(rec["quad_xy"]) == 4 else _bbox_to_quad(rec["bbox_xyxy"])
            self._paint_orig_quad(orig_quad, color, dash, label)
            return

        if rec and st in ("needs_manual_box", "rejected", "skipped"):
            banner_color = "#ff5252" if st in ("needs_manual_box", "rejected") else "#b0bec5"
            text = (
                f"NEEDS MANUAL REVIEW ({rec.get('failure_reason') or 'unclear'})"
                if st == "needs_manual_box"
                else st.upper()
            )
            self.canvas.create_text(18, 22, text=text, fill=banner_color, anchor="nw", font=("Segoe UI", 12, "bold"), tags="overlay")

    def _paint_orig_quad(self, orig_quad: List[List[float]], color: str, dash: Tuple[int, ...], label: str) -> None:
        flat = self._project_quad_to_canvas_flat(orig_quad)
        pb = self._project_quad_to_preview_aabb(orig_quad)
        x1 = self.offset_x + pb[0] * self.scale
        y1 = self.offset_y + pb[1] * self.scale
        x2 = self.offset_x + pb[2] * self.scale
        y2 = self.offset_y + pb[3] * self.scale
        self.canvas.create_polygon(flat, outline=color, fill="", width=3, dash=dash, tags="overlay")
        # Draw resize handles on the preview AABB corners (subtle dashed outline if box is tilted relative to preview)
        if not self._is_axis_aligned_in_preview(orig_quad):
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=1, dash=(3, 4), tags="overlay")
        for hx, hy in [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]:
            self.canvas.create_oval(hx - HANDLE_R, hy - HANDLE_R, hx + HANDLE_R, hy + HANDLE_R, fill="#ffffff", outline=color, width=2, tags="overlay")
        self.canvas.create_text(x1 + 4, max(14, y1 - 10), text=label, fill=color, anchor="sw", font=("Segoe UI", 10, "bold"), tags="overlay")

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
        if self.drag_mode is not None and self.preview_box is not None:
            return self.preview_box
        orig_quad, _ = self._active_orig_quad_and_box()
        return self._project_quad_to_preview_aabb(orig_quad) if orig_quad is not None else None

    def canvas_to_preview(self, x: float, y: float) -> Tuple[float, float]:
        pw, ph = self.preview_size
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
        for name, hx, hy in [("nw", x1, y1), ("ne", x2, y1), ("se", x2, y2), ("sw", x1, y2)]:
            if math.hypot(cx - hx, cy - hy) <= tol:
                return name
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return "move"
        return "draw"

    def begin_interact(self, e) -> None:
        if self.original is None:
            return
        self.canvas.focus_set()
        self._push_undo()
        mode = self._hit_test(e.x, e.y)
        self.drag_mode = mode
        self.drag_origin = self.canvas_to_preview(e.x, e.y)
        active = self._active_preview_box()
        if mode == "draw" or active is None:
            self.drag_mode = "draw"
            px, py = self.drag_origin
            self.preview_box = [px, py, px, py]
            self.drag_box_start = None
        else:
            self.preview_box = list(active)
            self.drag_box_start = list(active)

    def drag_interact(self, e) -> None:
        if self.drag_mode is None or self.drag_origin is None or self.preview_box is None:
            return
        px, py = self.canvas_to_preview(e.x, e.y)
        ox, oy = self.drag_origin
        pw, ph = self.preview_size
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
        mode = self.drag_mode
        pb = self.preview_box
        self.drag_mode = None
        self.drag_origin = None
        self.drag_box_start = None
        self.preview_box = None

        if not pb or (pb[2] - pb[0] < 4 or pb[3] - pb[1] < 4):
            # Ignore tiny accidental click; pop unused undo snapshot
            if self._undo_stack:
                self._undo_stack.pop()
            self._draw_overlay()
            return

        ow, oh = self.original.size
        pw, ph = self.preview_size
        if mode == "move" and self.box_dirty and self.draft_quad_orig is not None:
            # Translate canonical original quad verbatim (preserves tilt!)
            old_pb = self._project_quad_to_preview_aabb(self.draft_quad_orig)
            dx_p, dy_p = pb[0] - old_pb[0], pb[1] - old_pb[1]
            moved_prev = [(px + dx_p, py + dy_p) for px, py in self._project_quad_to_preview_pts(self.draft_quad_orig)]
            self.draft_quad_orig, self.draft_bbox_orig = map_quad_to_original(moved_prev, self.angle, ow, oh, pw, ph)
        elif mode == "move" and not self.box_dirty:
            orig_quad, _ = self._active_orig_quad_and_box()
            if orig_quad is not None:
                old_pb = self._project_quad_to_preview_aabb(orig_quad)
                dx_p, dy_p = pb[0] - old_pb[0], pb[1] - old_pb[1]
                moved_prev = [(px + dx_p, py + dy_p) for px, py in self._project_quad_to_preview_pts(orig_quad)]
                self.draft_quad_orig, self.draft_bbox_orig = map_quad_to_original(moved_prev, self.angle, ow, oh, pw, ph)
            else:
                quad_prev = [(pb[0], pb[1]), (pb[2], pb[1]), (pb[2], pb[3]), (pb[0], pb[3])]
                self.draft_quad_orig, self.draft_bbox_orig = map_quad_to_original(quad_prev, self.angle, ow, oh, pw, ph)
        else:
            # Draw or corner resize defines exact box in current straightened preview frame
            quad_prev = [(pb[0], pb[1]), (pb[2], pb[1]), (pb[2], pb[3]), (pb[0], pb[3])]
            self.draft_quad_orig, self.draft_bbox_orig = map_quad_to_original(quad_prev, self.angle, ow, oh, pw, ph)
        self.box_dirty = True
        self._draw_overlay()
        self.status.config(text=f"Draft box (orig coords): {self.draft_bbox_orig} at {self.angle}°. A approve, Z undo.")

    def _draft_to_original(self) -> Optional[Tuple[List[List[float]], List[int]]]:
        if self.draft_quad_orig is not None and self.draft_bbox_orig is not None:
            return _clone_quad(self.draft_quad_orig), list(self.draft_bbox_orig)
        return None

    def current_original_box(self) -> Optional[List[int]]:
        """Return original-image bbox_xyxy from unsaved draft or active saved/proposed box."""
        _, box = self._active_orig_quad_and_box()
        return box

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
        self.draft_quad_orig = None
        self.draft_bbox_orig = None
        self.preview_box = None
        self.box_dirty = False
        if rec.get("status") == "pending":
            self.meter.set(rec.get("meter_type", "unknown"))
            self.lighting.set(rec.get("lighting", "unclear"))
            self._set_angle_ui(int(rec.get("proposed_rotation_degrees", self.angle)) % 360)
        self.render(fast=False)
        self._update_status_labels(rec)

    def approve(self) -> None:
        key = self._current_key()
        rec = dict(self.annotations.get(key) or {})
        w, h = self.original.size
        if self.box_dirty and self.draft_quad_orig is not None:
            orig_quad = _clone_quad(self.draft_quad_orig)
            orig_box = _quad_to_clamped_xyxy(orig_quad, w, h)
            source = "human_edited_ai" if rec.get("source", "").startswith("ai_") else "human"
        elif rec.get("bbox_xyxy"):
            orig_box = list(rec["bbox_xyxy"])
            orig_quad = _clone_quad(rec.get("quad_xy")) if rec.get("quad_xy") else _bbox_to_quad(orig_box)
            source = "human_accepted_ai" if rec.get("source", "").startswith("ai_") else rec.get("source", "human")
        else:
            messagebox.showinfo("Draw box", "Draw a box around the complete odometer display (or press P for AI proposal / M for manual review).")
            return

        rec.update({
            "image": str(self.path.resolve()),
            "sha256": key,
            "width": w,
            "height": h,
            "bbox_xyxy": orig_box,
            "quad_xy": orig_quad,
            "rotation_degrees": self.angle,
            "meter_type": self.meter.get(),
            "lighting": self.lighting.get(),
            "approved": True,
            "status": "approved",
            "source": source,
            "failure_reason": "",
        })
        self._ensure_backup_once()
        self.annotations[key] = rec
        self.save()
        self.draft_quad_orig = None
        self.draft_bbox_orig = None
        self.preview_box = None
        self.box_dirty = False
        self.status.config(text=f"Saved approved box {orig_box} at {self.angle}°")
        self.move(1)

    def mark_manual_review(self, reason: Optional[str] = None) -> None:
        """Flag unclear or cut-off display for manual review without guessing a box."""
        key = self._current_key()
        existing = self.annotations.get(key)
        if existing and (existing.get("approved") or existing.get("status") == "approved"):
            if not messagebox.askyesno("Approved label exists", "Move this approved label back to manual review (unapproved)?"):
                return
        rec = dict(existing or {})
        w, h = self.original.size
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
            "status": "needs_manual_box",
            "source": "human_flagged_manual_review",
            "failure_reason": reason or self.manual_reason.get() or "unclear_or_blurry",
        })
        self._ensure_backup_once()
        self.annotations[key] = rec
        self.save()
        self.draft_quad_orig = None
        self.draft_bbox_orig = None
        self.preview_box = None
        self.box_dirty = False
        self.render(fast=False)
        self._update_status_labels(rec)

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
        self.draft_quad_orig = None
        self.draft_bbox_orig = None
        self.preview_box = None
        self.box_dirty = False
        self.render(fast=False)
        self._update_status_labels(rec)

    def skip(self) -> None:
        key = self._current_key()
        existing = self.annotations.get(key)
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

    def undo(self) -> None:
        if not self._undo_stack:
            self.status.config(text="Nothing to undo on this image.")
            return
        angle, quad, box, dirty = self._undo_stack.pop()
        self.draft_quad_orig = _clone_quad(quad)
        self.draft_bbox_orig = list(box) if box is not None else None
        self.box_dirty = dirty
        self.preview_box = None
        self._set_angle_ui(angle)
        self.render(fast=False)
        self.status.config(text=f"Undid last change (angle={self.angle}°, box={self.current_original_box()}).")

    def reset_edit(self) -> None:
        if self.box_dirty or self._undo_stack:
            self._push_undo()
        self.draft_quad_orig = None
        self.draft_bbox_orig = None
        self.preview_box = None
        self.box_dirty = False
        rec = self.annotations.get(self._current_key())
        if rec:
            self._set_angle_ui(int(rec.get("rotation_degrees", 0)) % 360)
            self.meter.set(rec.get("meter_type", "unknown"))
            self.lighting.set(rec.get("lighting", "unclear"))
        else:
            self._set_angle_ui(0)
        self.render(fast=False)
        self._update_status_labels(rec)

    def remove_label(self) -> None:
        key = self._current_key()
        existing = self.annotations.get(key)
        if existing and (existing.get("approved") or existing.get("status") == "approved"):
            if not messagebox.askyesno("Remove approved label", "Delete this approved annotation?"):
                return
        self._ensure_backup_once()
        self.annotations.pop(key, None)
        self.save()
        self.draft_quad_orig = None
        self.draft_bbox_orig = None
        self.preview_box = None
        self.box_dirty = False
        self.render(fast=False)
        self._update_status_labels(None)

    def save(self) -> None:
        atomic_write_json(self.output, {"version": self.version, "annotations": self.annotations})

    def move(self, step: int) -> None:
        self.index = max(0, min(len(self.paths) - 1, self.index + step))
        self.show_image()


def main() -> None:
    ap = argparse.ArgumentParser(description="Local odometer display box annotator with smooth rotation & AI proposals")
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
