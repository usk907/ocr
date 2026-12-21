# Urgent OCR results

The final 107-image run enabled the experimental flag. All reference labels are the existing provisional benchmark labels.

- Exact readings changed from 53/107 to 56/107.
- Recovered 3 of the 54 failures.
- Numerical regressions numbered 0.
- Simulated false acceptances changed from 4 to 0.
- Remaining incorrect nonblank readings numbered 39 and blank readings numbered 12.
- HTTP 200 responses numbered 107/107.

- ODO V 6.jpg changed from 27080 to 227080.
- odo_0160.jpg changed from 159601 to 15960.1.
- odo_0557.jpg changed from 5960 to 15960.1.

The 53 correct references had 2 review changes, 0 confidence changes and 0 redo changes. Before-and-after fields are recorded for every image.

Wall time averaged 1.794 s, P95 3.105 s and maximum 4.274 s. Model support was considered on 22 requests with 27 bounded proposals. Historical API processing time changed by +0.244 s on average. Historical timings are not a paired performance experiment. There were 0 experimental exceptions.

[Before and after](before_after.csv) · [Recovered](correctly_recovered.csv) · [Remaining incorrect](remaining_incorrect.csv) · [Remaining blank](remaining_blank.csv) · [Regressions](numerical_regressions.csv) · [False acceptances](false_automatic_acceptances.csv)
