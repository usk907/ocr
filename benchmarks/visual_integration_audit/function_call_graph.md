# Function call graph

```mermaid
flowchart TD
 A[POST /analyze] --> B[resolve_image_or_url] --> C[decode_and_resize] --> D[detect_lighting] --> E[run_best_pass] --> F[read_dashboard]
 F --> G[orientation OCR trials]
 G --> H[parse_odometer + decimal wheel]
 F --> I[adaptive/deskew conditional]
 F --> J[region recovery + validation]
 F --> K[cropped fallback conditional]
 F -->|value and full and orientation=0| L[run_visual_shadow if env=1]
 L --> M[locate_odometer_windows] --> N[verify_odometer_candidate] --> O[segment_digits/templates/reconstruction]
 E --> P[status + JSON response]
```

Actual visual path is conditional and shadow-only. /v2/analyze is a separate DashboardAnalyzer pipeline.
