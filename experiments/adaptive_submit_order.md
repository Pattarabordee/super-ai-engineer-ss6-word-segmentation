# Adaptive Variant Submit Order

Current best known private score:

```text
v_split_m10 = 0.95853
```

Round 2 conclusion:

```text
The split/merge axis peaked at v_split_m10.
Nearby variants around -10 were all worse.
```

Adaptive variants generated from LST20-only document similarity:

| Variant | Diff vs baseline | File |
|---|---:|---|
| `v_adapt_conservative` | 22 | `artifacts/variants/v_adapt_conservative.zip` |
| `v_adapt_medium` | 42 | `artifacts/variants/v_adapt_medium.zip` |
| `v_adapt_strong` | 131 | `artifacts/variants/v_adapt_strong.zip` |

Recommended submit order:

1. `artifacts/variants/v_adapt_strong.zip`
2. `artifacts/variants/v_adapt_medium.zip`
3. `artifacts/variants/v_adapt_conservative.zip`

Reason:

```text
The adaptive variants differ from baseline only slightly. Submit the strongest
one first because it is the only adaptive candidate with enough movement to show
a meaningful signal.
```

Decision rule:

```text
If v_adapt_strong beats 0.95853, generate stronger adaptive variants.
If v_adapt_strong is worse, only submit medium/conservative if you still have spare attempts.
If all adaptive variants fail, the remaining gap likely needs a new modeling axis, not more dictionary tuning.
```

Next modeling axis if adaptive fails:

```text
Train a real sequence boundary classifier or CRF-style model on LST20 only,
but only after recording these adaptive scores.
```
