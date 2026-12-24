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


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ('1', 'true', 'yes', 'on')


def _env_choice(name: str, default: str, allowed: tuple) -> str:
    value = os.getenv(name, default).strip().lower()
    if value not in allowed:
        raise ValueError(f'{name} must be one of {allowed}, got {value!r}')
    return value


# Optional HTRNet secondary recognizer (disabled by default for 1 GB EC2 safety).
HTR_ENABLED = _env_bool('HTR_ENABLED', False)
HTR_MODEL_PATH = os.getenv('HTR_MODEL_PATH', '/opt/ocr/models/htrnet/best_model.pt').strip()
HTR_CLASSES_PATH = os.getenv('HTR_CLASSES_PATH', '/opt/ocr/models/htrnet/classes.npy').strip()
HTR_BILL_MODE = _env_choice('HTR_BILL_MODE', 'off', ('off', 'shadow', 'experimental'))
HTR_ODOMETER_MODE = _env_choice('HTR_ODOMETER_MODE', 'off', ('off', 'shadow', 'experimental'))
HTR_DEVICE = os.getenv('HTR_DEVICE', 'cpu').strip()
HTR_DECODER = _env_choice('HTR_DECODER', 'greedy', ('greedy', 'beam'))
HTR_MAX_BATCH_SIZE = positive_int('HTR_MAX_BATCH_SIZE', 2)
HTR_INFERENCE_TIMEOUT_SECONDS = float(positive_int('HTR_INFERENCE_TIMEOUT_SECONDS', 10))
HTR_CPU_THREADS = positive_int('HTR_CPU_THREADS', 1)
HTR_MIN_AVAILABLE_RAM_MB = int(os.getenv('HTR_MIN_AVAILABLE_RAM_MB', '200'))
HTR_SHADOW_LOG_PATH = os.getenv('HTR_SHADOW_LOG_PATH', '').strip() or None
