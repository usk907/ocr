import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments' / 'display_alignment'))
import box_review


class _Canvas:
    def winfo_width(self): return 300
    def winfo_height(self): return 200
    def delete(self, *_args): pass
    def create_image(self, *_args, **_kwargs): pass
    def create_rectangle(self, *_args, **_kwargs): pass
    def create_text(self, *_args, **_kwargs): pass
    def configure(self, **_kwargs): pass


class _Var:
    def __init__(self): self.value = None
    def set(self, value): self.value = value


class _Store:
    def __init__(self, refs=None, decisions=None):
        self.db = None
        self.refs = refs or {}
        self._decisions = decisions or {}
        self.rows = [
            {'image': 'with-ref.jpg', 'sha256': 'a', 'inference_dimensions': [100, 80],
             'detections': [], 'status': 'no_detection', 'review_flags': []},
            {'image': 'without-ref.jpg', 'sha256': 'b', 'inference_dimensions': [100, 80],
             'detections': [], 'status': 'no_detection', 'review_flags': []},
        ]

    def decisions(self): return dict(self._decisions)
    def legacy_reference(self, name): return self.refs.get(name)
    def counts(self): return {'approved': 0, 'corrected': 0, 'uncertain': 0,
                              'no_display': 0, 'skipped': 0, 'remaining': 2}


class _Patch:
    def __init__(self, test): self.test = test
    def setattr(self, obj, name, value):
        old = getattr(obj, name)
        setattr(obj, name, value)
        self.test.addCleanup(setattr, obj, name, old)


def _reviewer(store, monkeypatch):
    reviewer = box_review.BoxReviewer.__new__(box_review.BoxReviewer)
    reviewer.store = store
    reviewer.index = 0
    reviewer.row = store.rows[0]
    reviewer.original = Image.new('RGB', (100, 80), 'white')
    reviewer.canvas = _Canvas()
    reviewer.info = _Var()
    reviewer.zoom = 1.0
    reviewer.draw_active = lambda: None
    reviewer.show_crop = lambda: None
    monkeypatch.setattr(box_review.ImageTk, 'PhotoImage', lambda image: image)
    monkeypatch.setattr(box_review.feedback, 'active', lambda _db: {'version': 'initial', 'metrics': None})
    return reviewer


class BoxReviewRedrawTests(unittest.TestCase):
    def setUp(self): self.monkeypatch = _Patch(self)

    def test_redraw_marks_historical_reference_as_unapproved(self):
        store = _Store(refs={'with-ref.jpg': {
            'bbox_xyxy': [10, 12, 60, 44], 'source_annotation': 'legacy.json',
            'source_approved_by_human': True,
        }})
        reviewer = _reviewer(store, self.monkeypatch)
        reviewer.redraw()
        self.assertIn('legacy.json', reviewer.info.value)
        self.assertIn('not a current approval', reviewer.info.value)
        self.assertEqual({}, store.decisions())

    def test_redraw_without_historical_reference_is_safe(self):
        reviewer = _reviewer(_Store(), self.monkeypatch)
        reviewer.redraw()
        self.assertNotIn('Historical box reference', reviewer.info.value)
        self.assertIn('remaining', reviewer.info.value)

    def test_redraw_with_existing_decision_keeps_reference_distinct(self):
        store = _Store(
            refs={'with-ref.jpg': {'bbox_xyxy': [10, 12, 60, 44], 'source_annotation': 'legacy.json'}},
            decisions={'with-ref.jpg': {'status': 'uncertain', 'reviewer_approved': False}},
        )
        reviewer = _reviewer(store, self.monkeypatch)
        reviewer.redraw()
        self.assertIn('Current review decision: uncertain', reviewer.info.value)
        self.assertIn('reference itself is not a current approval', reviewer.info.value)

    def test_redraw_switching_images_does_not_reuse_previous_reference(self):
        store = _Store(refs={'with-ref.jpg': {'bbox_xyxy': [10, 12, 60, 44], 'source_annotation': 'legacy.json'}})
        reviewer = _reviewer(store, self.monkeypatch)
        reviewer.redraw()
        self.assertIn('Historical box reference', reviewer.info.value)
        reviewer.index = 1
        reviewer.row = store.rows[1]
        reviewer.redraw()
        self.assertNotIn('Historical box reference', reviewer.info.value)


def _make_run(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    image_path = source / 'with-ref.jpg'
    Image.new('RGB', (100, 80), 'white').save(image_path)
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'config.json').write_text(json.dumps({'source': str(source), 'model': None}), encoding='utf-8')
    row = {'image': image_path.name, 'sha256': digest, 'inference_dimensions': [100, 80],
           'detections': [], 'status': 'no_detection'}
    (run / 'report.json').write_text(json.dumps({'images': [row]}), encoding='utf-8')
    (run / 'legacy_reference_boxes.json').write_text(json.dumps({'references': {
        image_path.name: {'bbox_xyxy': [10, 12, 60, 44], 'source_sha256': digest,
                          'source_annotation': 'legacy.json', 'source_approved_by_human': True}
    }}), encoding='utf-8')
    return run


class BoxReviewStoreAndStartupTests(unittest.TestCase):
    def test_review_store_loads_reference_for_selected_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = box_review.ReviewStore(_make_run(Path(tmp)))
            try:
                row = store.rows[0]
                reference = store.legacy_reference(row['image'])
                self.assertEqual([10.0, 12.0, 60.0, 44.0], reference['bbox_xyxy'])
                self.assertEqual(0, store.counts()['approved'])
            finally:
                store.db.close()

    def test_application_initialization_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = box_review.ReviewStore(_make_run(Path(tmp)))
            root = None
            try:
                try:
                    root = box_review.tk.Tk()
                except box_review.tk.TclError as exc:
                    self.skipTest(f'Tk display is unavailable: {exc}')
                root.withdraw()
                app = box_review.BoxReviewer(root, store)
                root.update()
                self.assertEqual('with-ref.jpg', app.row['image'])
                self.assertEqual([10.0, 12.0, 60.0, 44.0], app.box)
                self.assertIn('not a current approval', app.info.get())
                self.assertEqual(0, store.counts()['approved'])
                app.close()
                root = None
            finally:
                if root is not None:
                    try: root.destroy()
                    except Exception: pass
                store.db.close()


if __name__ == '__main__':
    unittest.main()
