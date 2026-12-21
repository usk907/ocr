import os
from typing import Optional
from fastapi import Header, HTTPException

# ==============================================================================
# SERVER MODE CONFIGURATION
# ==============================================================================
# --- ACTIVE: Local Development ---
OCR_HOST = "127.0.0.1"
OCR_PORT = 8002
OCR_API_KEY = ""  # Auth disabled locally

# --- ONLINE SERVER CONFIG (Uncomment below & comment local block above when live) ---
# OCR_HOST = "0.0.0.0"
# OCR_PORT = 8002
# OCR_API_KEY = os.getenv("OCR_API_KEY", "change-this-to-a-strong-secret").strip()


def verify_api_key(x_api_key: Optional[str] = Header(None)) -> None:
    """No-op locally. Enable BOTH the online config and auth check when deploying."""
    # --- ONLINE SERVER AUTH (Uncomment when deploying to live server) ---
    # if OCR_API_KEY and x_api_key != OCR_API_KEY:
    #     raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    return None
