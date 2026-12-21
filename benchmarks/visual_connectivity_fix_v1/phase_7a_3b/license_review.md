# License review

VisionState is the clearest candidate for continued mechanical experiments. Its model card and downloaded LICENSE state Apache-2.0. OICWS distinguishes AGPL-3.0 code from CC BY 4.0 weights. The isolated test compiled only the inspected network class with installed PyTorch, without importing its detection stack. Any future code redistribution or service integration needs the applicable notices and licensing review. OpenOCR code is Apache-2.0 but a separate release-weight license was not established. The legacy odometer checkpoint and Meter-OCR lack sufficiently clear weight terms for production recommendations.

Repository snapshots and downloaded license texts are preserved under experiments/specialized_ocr/research. These findings identify repository declarations and unresolved grants.

- [VisionState wheels v1/v2/v3](https://huggingface.co/oleost/visionstate-wheel-reader)
- [OICWS LCD](https://github.com/OICWS/lcd-digit-recognition)
- [Odometer Reading Extraction](https://github.com/chamandeep617/Odometer_Reading_Extraction)
- [Meter-OCR](https://github.com/Suikyoo/meter-ocr)
- [OpenOCR mobile RepSVTR](https://github.com/Topdu/OpenOCR/releases/tag/develop0.0.1)
