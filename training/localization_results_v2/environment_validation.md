# Environment validation

- Production OCR interpreter: `C:\Users\kusha\ocr\.venv\Scripts\python.exe`; Python 3.14.7 (64-bit).
- Preparation interpreter: `C:\Users\kusha\ocr\training\.venv\Scripts\python.exe`; Python 3.14.7 (64-bit). A pip installation attempt into the prep venv failed because this environment could not resolve `pypi.org` (DNS/network restriction). To run the pilot without altering production, the prep venv uses a `.pth` reference to the already installed OCR environment packages; no production packages were installed, upgraded, or removed. This makes the interpreter separate but dependencies are shared read-only, not duplicated into the prep venv.
- Versions visible in preparation environment: {'rapidocr': '3.10.1', 'onnxruntime': '1.32.0', 'opencv-python': '5.1.0.95', 'numpy': '2.5.5'}.
- Correct package/import is `rapidocr` / `from rapidocr import RapidOCR`. `rapidocr_onnxruntime` is not installed; the earlier failure came from checking the wrong package name. `RapidOCR()` initialized and inference ran successfully.
- Model files reused from the existing package cache: [{"name": "ch_ppocr_mobile_v2.0_cls_mobile.onnx", "bytes": 585532}, {"name": "PP-OCRv6_det_small.onnx", "bytes": 9929594}, {"name": "PP-OCRv6_rec_small.onnx", "bytes": 21234383}]. No model downloads or changes to OCR source were made.
- `requirements.txt` pins: fastapi==0.166.0, uvicorn==0.56.0, rapidocr==3.10.1, onnxruntime==1.32.0, opencv-python==5.1.0.95, numpy==2.5.5, python-multipart==0.0.34, httpx==0.29.0.
- Single-image smoke inference: `od1.jpg`, 1020x765, returned 7 OCR boxes, including a detected numeric run.
- Original archive: `dataset/train.zip` is absent in the current workspace. Recovery used `dataset/raw_images/` (796 files) and `dataset/faulty_odo/` (82 files).
