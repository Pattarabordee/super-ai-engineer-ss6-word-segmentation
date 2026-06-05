# Adaptive Sweep 2 Submit Order

Best known private score:

```text
v_adapt_strong = 0.95936
```

Adaptive trend:

```text
conservative 0.95684 < medium 0.95767 < strong 0.95936
```

Submit in this order:

1. `artifacts/variants/v_adapt_xstrong_k250_w8.zip`
2. `artifacts/variants/v_adapt_xstrong_k250_w12.zip`
3. `artifacts/variants/v_adapt_xstrong_k400_w8.zip`
4. `artifacts/variants/v_adapt_xstrong_k400_w12.zip`
5. `artifacts/variants/v_adapt_xstrong_k400_w18.zip`

Decision rule:

```text
If score keeps rising with weight/top_k, generate one more stronger sweep.
If score peaks, sweep narrowly around the best top_k/weight.
If all are worse than 0.95936, stop dictionary adaptation and move to a new model axis.
```
