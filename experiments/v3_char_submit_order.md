# V3 char guarded submit order

Current best known private score: `v_adapt_peak_k350_w12 = 0.96099`.

Recommended order:

| Order | Variant | ZIP | Diff vs peak | Diff vs baseline |
| --- | --- | --- | ---: | ---: |
| 1 | `v3_seed202_a2e6_1500k_guard_ab20_8` | `artifacts/variants/v3_seed202_a2e6_1500k_guard_ab20_8.zip` | 0 | 388 |
| 2 | `v3_seed202_a2e6_1500k_guard_ab20_7` | `artifacts/variants/v3_seed202_a2e6_1500k_guard_ab20_7.zip` | 658 | 1008 |
| 3 | `v3_seed202_a2e6_1500k_guard_ab20_6` | `artifacts/variants/v3_seed202_a2e6_1500k_guard_ab20_6.zip` | 668 | 1018 |
| 4 | `v3_seed202_a2e6_1500k_guard_ab20_5` | `artifacts/variants/v3_seed202_a2e6_1500k_guard_ab20_5.zip` | 672 | 1022 |
| 5 | `v3_seed202_a2e6_1500k_guard_ab20_0` | `artifacts/variants/v3_seed202_a2e6_1500k_guard_ab20_0.zip` | 706 | 1052 |
| 6 | `v3_seed202_a2e6_1500k_guard_ab18_0` | `artifacts/variants/v3_seed202_a2e6_1500k_guard_ab18_0.zip` | 837 | 1167 |
| 7 | `v3_seed202_a2e6_1500k_guard_ab16_0` | `artifacts/variants/v3_seed202_a2e6_1500k_guard_ab16_0.zip` | 971 | 1277 |

Stop rule:

- Submit the smallest-diff guarded variants first.
- If the first two variants do not beat `0.96099`, stop this v3 guarded axis.
- If one improves by `>=0.001`, sweep only nearby agree-bonus values.
