"""Bounded service work and image allocation checks."""
import asyncio
import io
import threading
import time

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError

from server_config import (OCR_BILL_REQUEST_TIMEOUT_SEC, OCR_MAX_IMAGE_PIXELS,
                           OCR_MAX_IMAGE_SIDE, OCR_REQUEST_TIMEOUT_SEC)


def request_deadline(request, seconds=OCR_REQUEST_TIMEOUT_SEC):
    if request is not None:
        deadline = getattr(request.state, 'ocr_deadline', None)
        if deadline is not None:
            return deadline
    return time.monotonic() + seconds


def check_image_header(content, *, max_pixels=OCR_MAX_IMAGE_PIXELS, max_side=OCR_MAX_IMAGE_SIDE):
    try:
        with Image.open(io.BytesIO(content)) as image:
            width, height = image.size
    except Image.DecompressionBombError as exc:
        raise HTTPException(status_code=413, detail='Image dimensions exceed limit') from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError('Invalid or unsupported image content') from exc
    if width <= 0 or height <= 0 or max(width, height) > max_side or width * height > max_pixels:
        raise HTTPException(status_code=413, detail='Image dimensions exceed limit')
    return width, height


class BoundedWorker:
    """Reserve capacity until the underlying native work actually finishes."""
    def __init__(self, capacity, *, serialized=False):
        self.capacity = threading.BoundedSemaphore(capacity)
        self.lock = threading.Lock() if serialized else None

    async def run(self, callback, deadline):
        if deadline <= time.monotonic():
            raise HTTPException(status_code=504, detail='OCR request deadline exceeded')
        if not self.capacity.acquire(blocking=False):
            raise HTTPException(status_code=503, detail='OCR service occupied, retry later', headers={'Retry-After': '1'})

        def work():
            try:
                if self.lock is None:
                    return callback()
                with self.lock:
                    if deadline <= time.monotonic():
                        raise HTTPException(status_code=504, detail='OCR request deadline exceeded')
                    return callback()
            finally:
                self.capacity.release()

        task = asyncio.create_task(asyncio.to_thread(work))
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=max(0, deadline - time.monotonic()))
        except TimeoutError as exc:
            task.add_done_callback(lambda completed: completed.exception() if not completed.cancelled() else None)
            raise HTTPException(status_code=504, detail='OCR request deadline exceeded') from exc
        except asyncio.CancelledError:
            task.add_done_callback(lambda completed: completed.exception() if not completed.cancelled() else None)
            raise


class RequestSizeLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('method') != 'POST':
            await self.app(scope, receive, send)
            return
        bill = scope.get('path', '').startswith('/api/bill-ocr')
        byte_limit = (11 if bill else 21) * 1024 * 1024
        deadline = time.monotonic() + (OCR_BILL_REQUEST_TIMEOUT_SEC if bill else OCR_REQUEST_TIMEOUT_SEC)
        scope.setdefault('state', {})['ocr_deadline'] = deadline
        headers = dict(scope.get('headers', ()))
        length = headers.get(b'content-length')
        if length is not None and length.isdigit() and int(length) > byte_limit:
            from starlette.responses import JSONResponse
            await JSONResponse({'detail': 'Request body exceeds limit'}, status_code=413)(scope, receive, send)
            return
        consumed = 0

        async def bounded_receive():
            nonlocal consumed
            try:
                message = await asyncio.wait_for(receive(), timeout=max(0, deadline - time.monotonic()))
            except TimeoutError as exc:
                raise HTTPException(status_code=408, detail='Request upload timed out') from exc
            if message.get('type') == 'http.request':
                consumed += len(message.get('body', b''))
                if consumed > byte_limit:
                    raise HTTPException(status_code=413, detail='Request body exceeds limit')
            return message

        await self.app(scope, bounded_receive, send)
