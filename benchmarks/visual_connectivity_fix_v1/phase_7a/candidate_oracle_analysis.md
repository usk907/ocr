# Candidate availability and oracle analysis

Among 107 images with preserved expected readings, 50/107 have a numerically exact legacy winner, 62/107 have a raw digit string match somewhere in captured `[OCR-RANK]` logs, and 57/107 have a numeric value match in those logs. The raw digit match is only a text-log proxy, not proof that the candidate is a complete, correctly localized physical display. Candidate values are emitted repeatedly across passes and logs do not contain a structured all-candidate inventory.

A theoretical oracle selecting an exact reference-matching structured candidate is **not estimable** from these artifacts. No oracle improvement is claimed and labels were not used at runtime. Failure labels B–H require manual image and candidate provenance review; unavailability in the rank log is not proof that OCR never proposed a reading.
