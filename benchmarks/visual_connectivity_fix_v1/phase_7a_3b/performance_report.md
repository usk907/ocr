# CPU performance

Each model ran in its own process with two intra-op threads and one inter-op thread. Timing includes cold first inference among window samples. Full display times include preprocessing in the CSVs.

| Model | Initialization ms | Mean inference ms/window | Max ms/window | Peak process MiB |
|---|---:|---:|---:|---:|
| wheels-v1 | 12.7 | 1.03 | 2.23 | 87.2 |
| wheels-v2 | 22.2 | 2.83 | 5.15 | 93.8 |
| wheels-v3 | 18.7 | 3.04 | 5.22 | 93.6 |
| lcd | 3367.8 | 16.62 | 84.25 | 276.9 |
| openocr | 87.9 | 13.95 | 15.83 | 113.7 |

The wheel models batch all visible cells in one call. Per-digit observations retain batch evidence, not a claim of independently measured single-cell latency. A separate single-cell probe is recorded below when available. No packages were installed. These local experiments do not establish performance in AWS with two vCPUs and 1 GB RAM.

Single-wheel probes used 60 calls per model from the six visible od51 positions, with preprocessing outside the timer.

- wheels-v1 mean 0.205 ms, maximum 0.770 ms.
- wheels-v2 mean 0.540 ms, maximum 0.733 ms.
- wheels-v3 mean 0.534 ms, maximum 0.725 ms.
