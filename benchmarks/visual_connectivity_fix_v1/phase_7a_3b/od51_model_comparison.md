# od51 physical wheel comparison

The complete clockwise saved crop was segmented using panel geometry and the saved OCR digit count. The expected digits were used only after inference for comparison. All three wheel models and OpenOCR produced 816064 from that crop. The wheels supplied independent hypotheses for all four positions left uncertain by adaptive verification. The model position posterior is not a calibrated probability of a correct vehicle reading. Fractional placement remains separate.

| Position | Saved OCR | Synthetic | Adaptive | v1 | v2 | v3 |
|---|---|---|---|---|---|---|
| 0 | 8 | 8 | 8 | 8 | 8 | 8 |
| 1 | 1 | 8 | 1 | 1 | 1 | 1 |
| 2 | 6 | 0 | 5 | 6 | 6 | 6 |
| 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | 6 | 7 | 9 | 6 | 6 | 6 |
| 5 | 4 | 1 | 4 | 4 | 4 | 4 |

The clipped region crop produced 163064 with v1 and 166064 with v2/v3, showing the effect of missing digit geometry. No end-to-end API improvement is claimed.
