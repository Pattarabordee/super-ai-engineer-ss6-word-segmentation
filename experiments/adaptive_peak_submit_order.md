# Adaptive Peak Sweep Submit Order

Best known private score:

```text
v_adapt_xstrong_k400_w12 = 0.96055
```

Trend:

```text
k250/w8  = 0.96039
k250/w12 = 0.96049
k400/w8  = 0.95915
k400/w12 = 0.96055
k400/w18 = 0.95959
```

Submit in this order:

1. `artifacts/variants/v_adapt_peak_k450_w12.zip`
2. `artifacts/variants/v_adapt_peak_k350_w12.zip`
3. `artifacts/variants/v_adapt_peak_k500_w12.zip`
4. `artifacts/variants/v_adapt_peak_k400_w10.zip`
5. `artifacts/variants/v_adapt_peak_k400_w14.zip`

Lower priority if attempts remain:

```text
artifacts/variants/v_adapt_peak_k300_w12.zip
artifacts/variants/v_adapt_peak_k500_w10.zip
artifacts/variants/v_adapt_peak_k500_w14.zip
```

Decision rule:

```text
If none beats 0.96055 by at least 0.001, stop dictionary adaptation.
The remaining gap to 0.972 likely requires a new model axis.
```
