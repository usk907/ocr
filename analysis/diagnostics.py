"""Encoding-safe output for best-effort OCR diagnostic messages."""

import locale
import os
import sys


def diagnostic_print(*values, sep=" ", end="\n", file=None, flush=False):
    """Write diagnostics without letting unsupported Unicode break OCR.

    Recognition values are never changed. If the configured text stream cannot
    encode a diagnostic, only the emitted representation is escaped. Other
    stream errors are allowed to propagate.
    """
    default = '1' if os.getenv('OCR_HOST', '127.0.0.1') in ('127.0.0.1', 'localhost', '::1') else '0'
    if file is None and os.getenv('OCR_DIAGNOSTICS', default) == '0':
        return
    stream = file if file is not None else sys.stdout
    message = sep.join(str(value) for value in values) + end
    try:
        stream.write(message)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or locale.getpreferredencoding(False) or "utf-8"
        safe_message = message.encode(encoding, errors="backslashreplace").decode(encoding)
        stream.write(safe_message)
    if flush:
        stream.flush()
