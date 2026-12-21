# Performance report

Eight API images were each run once with shadow off then on in one local TestClient process. Semantic responses were equal for all eight. Paired wall-time deltas (on minus off) ranged −0.542 to +0.088 s; negative values demonstrate OCR/runtime variance, not speedup. Actual shadow invocation was restricted to selected full-family candidates; region winners skipped. OpenCV orientation recreation is one rotated frame allocation only when enabled. Templates remain cached. No peak RSS measurement or AWS extrapolation was made.
