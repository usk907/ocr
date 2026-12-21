"""Isolated additive odometer recovery package.

Controlled by environment flags (both disabled by default):
  - OCR_ADDITIONAL_RECOVERY=1: enable additive recovery when baseline has issues
  - OCR_ADDITIONAL_RECOVERY_SHADOW=1: run recovery for diagnostic audit only without altering API responses
"""

from .dispatcher import (
    consume_last_audit,
    is_additional_recovery_enabled,
    is_additional_recovery_shadow,
    run_additional_recovery,
)

__all__ = [
    "consume_last_audit",
    "is_additional_recovery_enabled",
    "is_additional_recovery_shadow",
    "run_additional_recovery",
]
