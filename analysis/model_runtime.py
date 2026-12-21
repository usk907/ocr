"""Configurable CPU inference settings without changing default recognition models."""
import os

import cv2
from rapidocr import RapidOCR


def _thread_setting(name):
    raw = os.getenv(name)
    if raw is None:
        return None
    value = int(raw)
    if value <= 0:
        raise ValueError(f'{name} must be positive')
    return value


def create_rapidocr():
    params = {}
    for environment, setting in [('OCR_ORT_INTRA_THREADS', 'intra_op_num_threads'),
                                 ('OCR_ORT_INTER_THREADS', 'inter_op_num_threads')]:
        value = _thread_setting(environment)
        if value is not None:
            params[f'EngineConfig.onnxruntime.{setting}'] = value
    threads = _thread_setting('OCR_OPENCV_THREADS')
    if threads is not None:
        cv2.setNumThreads(threads)
    return RapidOCR(params=params or None)
