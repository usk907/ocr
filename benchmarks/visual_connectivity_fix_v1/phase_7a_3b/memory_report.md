# Memory measurements

Windows GetProcessMemoryInfo PeakWorkingSetSize was read in each isolated model process after inference. The peak includes Python, OpenCV and all imported comparison modules. It excludes the full RapidOCR service and concurrent requests. Peak measurements are in model_comparison.csv and performance_report.md. Adding a model to the 497 MiB baseline cannot be estimated by adding independent process peaks.
