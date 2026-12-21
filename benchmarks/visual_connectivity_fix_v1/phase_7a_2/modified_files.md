# Modified files and backups

Timestamped backup folder: [`backups/phase_7a_2_20261216_134230/`](C:/Users/kusha/ocr/backups/phase_7a_2_20261216_134230/). Original source SHA-256 values and saved paths are in [`backup_manifest.txt`](C:/Users/kusha/ocr/backups/phase_7a_2_20261216_134230/backup_manifest.txt). The new diagnostics module and new test file had no previous versions.

| File | Change | Current SHA-256 |
|---|---|---|
| `main.py` | Safe diagnostics for initialization errors. | `aa4e4017799b151bbb8602d9f8312d54fd40696884f9a32379ad724692e54467` |
| `analysis/diagnostics.py` | New encoding-safe output helper; only diagnostic representation is escaped. | `74d7d47c097d17630c072d9208a3c5680845f9485e442ed091764f6375eddf3c` |
| `analysis/reliability.py` | Safe diagnostics; orientation-normalized candidate rectification and short-fragment guard. | `0078cc82212a3a9492a590127bcd2243ac657b7bb1a730ff7318e3ab447672ea` |
| `analysis/cropped_odometer.py` | Safe diagnostics; transform metadata scope fixed in crop handler; removed undefined name in decimal-wheel helper. | `70be0b920a898dec5d09267e151b5e03bac2d2535a09e7f5a4971ce6b31c0c91` |
| `analysis/digit_segmentation.py` | Safe diagnostics. | `c57bba75bf4e79e628f8d126c6d52b8b498f0ccab645d3ce892cfa9eee4dbe3a` |
| `analysis/odometer_localization.py` | Safe diagnostics. | `f6ef1b4326cd409455dbe4ae1a20cd2140a1aeb673c5ff9e1a41362d6d295a73` |
| `analysis/visual_pipeline.py` | Safe diagnostics. | `c203938e8b005370a50f3a15616a707eb896cd1acb0114af2cd5c403d9fb0b3e` |
| `analysis/visual_verification.py` | Safe diagnostics. | `a61dde10431614daec46dea2223a112afeea4f72fb0316d7df0df4373da702da` |
| `tests/test_unicode_diagnostics.py` | Seven cp1252, failure-propagation, rectification and crop-transform tests. | `dd378223ed9fcb2e3c478b9fbaeb5ce32840cf1279b98a0d1064b34549d7a1e5` |
