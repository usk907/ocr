# Detector annotation mode

Start from project root: `training\.venv\Scripts\python.exe training\annotation_tool\detector_serve.py` then open http://127.0.0.1:8765/detector. This mode writes only `training/annotations/detector_annotations.json`. Originals are served read-only.

Shortcuts: arrows/N/P next or previous; M/D type; A approve; S skip; R rotate; +/- zoom; Delete clear. Box drawing, moving and resizing autosave. Approval requires both a box and selected class. A yellow dashed pilot box is an unverified suggestion.
