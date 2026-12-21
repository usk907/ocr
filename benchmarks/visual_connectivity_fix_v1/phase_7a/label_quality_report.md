# Label quality and dataset splits

The local corpus contains 878 images: 82 under `dataset/faulty_odo` and 796 under `dataset/raw_images`. The original `Faulty Odo.zip` was not found. The validation label CSV has 128 rows, but no separate 128-image bundle was located; labels linked by filename into the local corpus where possible.

The customer ground-truth CSV records 43 expected readings and 39 images without readings (34 partially readable, 5 unreadable). Its 43 labeled rows have `manual_verification=False`, so this report treats them as provisional rather than independently verified. The validation CSV records 64 expected readings as clearly readable, but provides no independent verification provenance; those are previously recorded and not independently rechecked. This run has 0 independently verified labels and 0 untouched held-out samples. There are 107 labeled records linked by filename, from these two prior sources; evaluation results must be interpreted as development/prior-use results.

The manifest preserves expected labels only from source tables, records readability and display family when available, and groups byte-identical images by SHA-256. Same-vehicle or other correlated-image relationships are not identifiable from available metadata. All items are assigned development/prior-use or unlabeled; no held-out split is represented.
