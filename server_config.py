import hmac
import os
from typing import Optional

from fastapi import Header, HTTPException


def positive_int(name, default):
    value = int(os.environ.get(name, str(default)))
    if value <= 0:
        raise ValueError(f'{name} must be positive')
    return value


OCR_HOST = os.getenv('OCR_HOST', '127.0.0.1')
OCR_PORT = positive_int('OCR_PORT', 8002)
OCR_API_KEY = os.getenv('OCR_API_KEY', '').strip()
OCR_LOCAL = OCR_HOST in ('127.0.0.1', 'localhost', '::1')
OCR_ALLOWED_IMAGE_HOSTS = frozenset(
    name.strip().lower().rstrip('.')
    for name in os.getenv('OCR_ALLOWED_IMAGE_HOSTS', '').split(',') if name.strip()
)
if not OCR_LOCAL and not OCR_API_KEY:
    raise RuntimeError('OCR_API_KEY is required for a non-loopback OCR listener')
if not OCR_LOCAL and not OCR_ALLOWED_IMAGE_HOSTS:
    raise RuntimeError('OCR_ALLOWED_IMAGE_HOSTS is required for a non-loopback OCR listener')

OCR_REQUEST_TIMEOUT_SEC = positive_int('OCR_REQUEST_TIMEOUT_SEC', 60)
OCR_BILL_REQUEST_TIMEOUT_SEC = positive_int('OCR_BILL_REQUEST_TIMEOUT_SEC', 120)
OCR_MAX_PENDING = positive_int('OCR_MAX_PENDING', 2)
OCR_FETCH_MAX_PENDING = positive_int('OCR_FETCH_MAX_PENDING', 4)
OCR_MAX_IMAGE_PIXELS = positive_int('OCR_MAX_IMAGE_PIXELS', 24_000_000)
OCR_NATIVE_SOURCE_MAX_PIXELS = positive_int('OCR_NATIVE_SOURCE_MAX_PIXELS', 12_000_000)
OCR_MAX_IMAGE_SIDE = positive_int('OCR_MAX_IMAGE_SIDE', 12000)


def verify_api_key(x_api_key: Optional[str] = Header(None)) -> None:
    if OCR_API_KEY and (not x_api_key or not hmac.compare_digest(
            x_api_key.encode('utf-8'), OCR_API_KEY.encode('utf-8'))):
        raise HTTPException(status_code=401, detail='Invalid or missing X-API-Key')
