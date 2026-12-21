# Recommendation

Continue isolated mechanical evaluation with VisionState v3. It recognized the six visible od51 wheels, including the two confused 6s, using a 6.1 MB native ONNX graph and the existing CPU runtime. Its performance across the other saved candidates is inconsistent and strongly affected by crop quality. Retain raw fractional wheel positions and verify panel completeness before considering row constraints. The current experimental decoder rounds each wheel independently and does not port the original application counter logic.

OpenOCR is a useful general-recognition comparator and read all three manually isolated digital controls. Weight licensing needs clarification before a production recommendation. OICWS CRNN performed poorly even on the manual controls in this dataset. No digital specialist has demonstrated a suitable production improvement here.

- [VisionState wheels v1/v2/v3](https://huggingface.co/oleost/visionstate-wheel-reader)
- [OICWS LCD](https://github.com/OICWS/lcd-digit-recognition)
- [Odometer Reading Extraction](https://github.com/chamandeep617/Odometer_Reading_Extraction)
- [Meter-OCR](https://github.com/Suikyoo/meter-ocr)
- [OpenOCR mobile RepSVTR](https://github.com/Topdu/OpenOCR/releases/tag/develop0.0.1)
