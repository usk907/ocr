# Rollback

1. Keep both recovery flags at 0 (the default).
2. To remove this isolated routing change, remove `analysis/additional_recovery/display_type.py`, revert `analysis/additional_recovery/dispatcher.py` to the frozen copy in `backup_20261217_125709`, and remove `tests/test_additional_recovery_routing.py`.
3. Do not restore files outside the isolated package unless intentionally reverting later authorized edits.
