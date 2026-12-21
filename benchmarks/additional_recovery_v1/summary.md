# Additional recovery phase results

- Dataset: 31 confirmed images; 22 verified readings and 9 unverified.
- Exact verified readings: disabled 0/22, shadow 0/22, enabled 0/22. No exact-reading improvement.
- Mean wall latency: disabled 1.937 s, shadow 4.931 s, enabled 4.861 s. P95: 2.809 s, 6.020 s, 5.821 s respectively.
- The enabled implementation remains unsuitable for release due to no accuracy lift and substantial latency overhead. Flags remain disabled by default.
- Memory counters reported 0.0 MB in the runner; this is an unavailable measurement, not zero memory usage.
- Existing suite plus new routing tests: 172 passed.
- New work: conservative odometer-window classifier and stage-quota routing.
