# Processing latency

The latest 107 recorded results average 1.794 seconds per request, with P95 3.105 seconds and maximum 4.274 seconds. VisionState support was considered on 22 of 107 requests, across 27 bounded proposals. Average API time differs from historical baseline by +0.244 seconds. That difference includes environmental and instrumentation variation. The runner captured full trial records. The first wheel call includes lazy session setup, and the 107 samples are not a paired cold/warm resource study.

The initial 107-image sweep is preserved in initial_final_results.jsonl. Following the fix that prevented duplicate confirmation crops from affecting confidence, seven affected images were retested. final_results.jsonl uses those latest results for the seven images and the initial sweep for the other 100, with result_origin recorded per row. Four further requests verified the acceptance safeguards with the experimental flag off.
