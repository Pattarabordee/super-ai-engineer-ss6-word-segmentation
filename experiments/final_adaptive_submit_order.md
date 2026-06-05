# Final adaptive submit order

Current best known private score: `v_adapt_peak_k350_w12 = 0.96099`.

Submit in this order and stop early if a candidate improves by less than `0.001` for two consecutive refinements.

| Order | Variant | ZIP | Diff vs baseline | Rationale |
| --- | --- | --- | ---: | --- |
| 1 | `v_adapt_peak_k300_w12` | `artifacts/variants/v_adapt_peak_k300_w12.zip` | 363 | `{"ngram": 5, "top_k": 300, "weight": 12.0}` |
| 2 | `v_adapt_final_k325_w12` | `artifacts/variants/v_adapt_final_k325_w12.zip` | 385 | `{"ngram": 5, "top_k": 325, "weight": 12.0}` |
| 3 | `v_adapt_final_k350_w11` | `artifacts/variants/v_adapt_final_k350_w11.zip` | 350 | `{"ngram": 5, "top_k": 350, "weight": 11.0}` |
| 4 | `v_adapt_final_k350_w13` | `artifacts/variants/v_adapt_final_k350_w13.zip` | 408 | `{"ngram": 5, "top_k": 350, "weight": 13.0}` |
| 5 | `v_adapt_final_k375_w12` | `artifacts/variants/v_adapt_final_k375_w12.zip` | 415 | `{"ngram": 5, "top_k": 375, "weight": 12.0}` |
| 6 | `v_adapt_split_k350_w12_m11` | `artifacts/variants/v_adapt_split_k350_w12_m11.zip` | 833 | `{"dict_bonus": -11.0, "ngram": 5, "top_k": 350, "weight": 12.0}` |
| 7 | `v_adapt_split_k350_w12_m10_5` | `artifacts/variants/v_adapt_split_k350_w12_m10_5.zip` | 1063 | `{"dict_bonus": -10.5, "ngram": 5, "top_k": 350, "weight": 12.0}` |
| 8 | `v_adapt_split_k350_w12_m10` | `artifacts/variants/v_adapt_split_k350_w12_m10.zip` | 1223 | `{"dict_bonus": -10.0, "ngram": 5, "top_k": 350, "weight": 12.0}` |

Promotion rule:

- If a narrow adaptive variant beats `0.96099` by `>=0.001`, sweep only around that variant.
- If adaptive+split variants lose, stop dictionary calibration; the split signal is already saturated.
- If none beat `0.96099`, move to a new model axis rather than wider blind dictionary tuning.
