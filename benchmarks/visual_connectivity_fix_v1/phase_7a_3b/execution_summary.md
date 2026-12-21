# Specialized model experiments

Investigated five repositories. Downloaded and ran five recognizers comprising three VisionState variants, OICWS CRNN and OpenOCR mobile. The 55-image manifest covers 54 remaining failures plus od51. Automatic saved crop experiments covered 40 images, comprising 29 mechanical and 11 digital cases. Other cases lacked stored windows or usable OCR counts. The rest retain explicit coverage records. Wheel models evaluated 49 windows each, CRNN 20 and OpenOCR 69. Supplemental manual digital controls used three crops.

The offline wheel/adaptive hybrid retained 6 of 258 cell hypotheses. 3 agreed with a same-count saved reference proxy. The remaining hypotheses abstained. Reference labels are provisional and matching count does not establish alignment.

Production Python hashes were checked at the end and matched the recorded snapshot. Five downloaded ONNX/checkpoint models, dictionary and config hashes are in download_manifest.csv. The three VisionState files also matched the hashes published through Hugging Face LFS metadata. Experimental preprocessing is described in evaluate.py. Model sizes, declared licensing and unresolved terms are in model_availability.csv.
