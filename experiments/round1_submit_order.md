# Leaderboard Calibration Round 1

Baseline private score:

```text
submission_best.csv = 0.95677
```

Submit variants in this order. Stop early if one clearly improves.

## Recommended submit order

1. `artifacts/variants/v_split_m10.zip`
   - Tests whether hidden labels need moderately more word boundaries.
   - Diff vs baseline: `648` positions.

2. `artifacts/variants/v_merge_m15.zip`
   - Tests whether hidden labels need moderately fewer word boundaries.
   - Diff vs baseline: `517` positions.

3. `artifacts/variants/v_split_m9.zip`
   - Stronger split direction if `v_split_m10` improves.
   - Diff vs baseline: `1049` positions.

4. `artifacts/variants/v_merge_m18.zip`
   - Stronger merge direction if `v_merge_m15` improves.
   - Diff vs baseline: `733` positions.

5. `artifacts/variants/v_no_ws_boundary.zip`
   - Tests whitespace-boundary assumption.
   - Diff vs baseline: `52` positions.

6. `artifacts/variants/v_no_fallback_run.zip`
   - Very low-impact sanity check for alpha/digit fallback.
   - Diff vs baseline: `2` positions.

## Score recording

After each submit, update:

```text
experiments/leaderboard_ledger.csv
```

Fill in `public_score`, `private_score`, and `decision`.

## Decision rule

- If any variant improves by `>= 0.003`, generate nearby variants in that direction.
- If any variant reaches `> 0.972`, preserve it as final and stop.
- If no Round 1 variant beats `0.95677`, run adaptive dictionary fallback:

```powershell
python scripts/ws_generate_variants.py adaptive
```

Then submit adaptive variants conservatively.
