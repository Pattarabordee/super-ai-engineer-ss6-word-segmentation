# Dictionary tuning stop decision

Best known private score: `v_adapt_peak_k350_w12 = 0.96099`.

Final adaptive sweep results did not beat the peak:

| Variant | Private score | Decision |
| --- | ---: | --- |
| `v_adapt_final_k325_w12` | 0.96070 | below peak |
| `v_adapt_final_k350_w11` | 0.96047 | below peak |
| `v_adapt_final_k350_w13` | 0.96057 | below peak |
| `v_adapt_final_k375_w12` | 0.96054 | below peak |
| `v_adapt_split_k350_w12_m11` | 0.96046 | adaptive+split no gain |
| `v_adapt_split_k350_w12_m10_5` | 0.95735 | split too strong |
| `v_adapt_split_k350_w12_m10` | 0.95553 | split too strong |

Conclusion: stop dictionary/adaptive calibration. The remaining gap to `>0.972` is about `+0.011`, which likely requires a new model axis rather than wider leaderboard sweeps.

Next recommended axis: train a character-level sequence model or stronger stacked classifier using LST20 only, then decode with legal B/I/E constraints and optionally blend with the best adaptive dictionary.
