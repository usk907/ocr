# Local resource measurements

- Catalog disk size 155,613 bytes across the manifest and original crop files. Decoded crop and mask buffers 290,076 bytes. Python and OpenCV overhead is excluded from the buffer measurement.
- Cached loader cold 91.2 ms, warm 0.0008 ms.
- Adaptive window work averaged 27.0 ms and peaked at 104.2 ms. Uncached averaged 54.1 ms across 175 windows. Cached averaged 0.5 ms across 179 calls.
- Mean paired request delta +144 ms and maximum +297 ms across 6 photos with adaptive plus legacy shadow versus legacy shadow only. This is a small sequential local sample.
- Windows peak process working set 497.1 MiB. It includes the application, RapidOCR, OpenCV, the test client and instrumentation. The run does not measure a two-vCPU deployment.
