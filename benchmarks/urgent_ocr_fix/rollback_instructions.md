# Rollback

To disable experimental selection, remove OCR_EXPERIMENTAL_RANKING from the service environment or set it to 0, then restart the service process. Acceptance safeguards remain active.

For complete restoration, copy the pre-urgent source back and restart the process.

~~~powershell
Copy-Item -LiteralPath 'C:/Users/kusha/ocr/backups/urgent_ocr_20261216_150347/analysis/reliability.py' -Destination 'C:/Users/kusha/ocr/analysis/reliability.py'
~~~

Verify the restored SHA-256 against backups/urgent_ocr_20261216_150347/backup_manifest.txt. The added supporting_wheels.py is unused after source restoration. Retain benchmark artifacts and backups.

