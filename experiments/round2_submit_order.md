# Round 2 Submit Order: Split Sweep Around -10

Round 1 evidence:

```text
baseline private = 0.95677
v_split_m10 private = 0.95853  (best so far, +0.00176)
v_split_m9 private  = 0.95519  (too much split)
merge variants worsened
```

Submit in this order:

1. `artifacts/variants/v_split_m10_5.zip`
2. `artifacts/variants/v_split_m10_25.zip`
3. `artifacts/variants/v_split_m10_75.zip`
4. `artifacts/variants/v_split_m9_75.zip`
5. `artifacts/variants/v_split_m9_5.zip`

Decision rule:

```text
If one beats 0.95853, sweep tightly around that value.
If none beat 0.95853, keep v_split_m10 as current best and run adaptive fallback.
If any jumps by >=0.003, prioritize that direction immediately.
```

Record scores in:

```text
experiments/leaderboard_ledger.csv
```
