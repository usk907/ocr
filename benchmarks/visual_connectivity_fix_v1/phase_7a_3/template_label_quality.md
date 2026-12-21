# Template label quality and manual annotation

The seed catalog contains 65 cropped assets. The loader produced 64 usable masks from 12 source photographs in the targeted collection. Digit identities were transcribed by reading the visible crops, separate from the saved whole-image OCR reading and benchmark label. This is a single manual visual review. One unclear wheel sample remains marked unverified in the annotation and asset manifest and failed mask extraction. Unverified samples are ineligible for matching.

The catalog contains white-on-dark and dark-on-light mechanical wheels, narrow and wide digits, varying strokes, curved wheel captures and photographed segmented LCD or emissive shapes. Emissive display categories describe visual evidence and are not hardware identifications. Other electronic samples are retained separately from supported matching families. The mask sheet identifies several causes of imperfect template masks despite clear identities, including white wheel texture, bezel fragments and merged electronic strokes. Some digits or display families still lack a usable real exemplar.

To annotate more samples, record the visible digit, fractional bounding box, polarity, display family and review status in [digit_annotations.csv](digit_annotations.csv). Record the original source photo and all known related-capture groups in [source_enrollments.csv](source_enrollments.csv). Run [build_digit_catalog.py](build_digit_catalog.py) with those two CSVs and analysis/template_data as the output directory. It hashes original photos and writes only the individual digit crops.

Runtime excludes exact source hashes and any intersecting trusted group. It conservatively excludes the whole acquisition cohort of enrolled sources and uses synthetic fallback for unknown photographs. Enrollment covers 45 reviewed captures. Phase 7A supplied no correlation annotations, so enrollment uses coarse acquisition cohorts and visible repeat groups. This seed catalog cannot establish independence for undocumented cross-cohort repeats.

[Template manifest](template_library_manifest.csv) · [Original crops beside normalized masks](debug_images/template_catalog_contact_sheet.jpg)

