# Post-Submit Playbook

Use this after submitting:

```text
submissions/submission_best.csv
```

## If public leaderboard is strong

If the public score is close to the local holdout range:

```text
Expected local range: about 0.971-0.973 Macro F1
```

Recommended action:

```text
Stop tuning and keep this submission.
```

Reason: further modeling is likely to overfit public leaderboard noise or spend
time for marginal gain.

## If public leaderboard is moderately lower

If public score is roughly:

```text
0.94 - 0.97
```

Recommended action:

```text
Do targeted analysis before changing the model.
```

Check these first:

```text
1. Confirm Kaggle accepted exactly 35182 rows.
2. Confirm no upload encoding issue.
3. Compare public score against the old dictionary and tuned submissions if you have spare submissions.
4. Inspect whether English/digit runs, punctuation, or space-adjacent characters are likely mismatched.
```

Only then consider a small post-processing variant.

## If public leaderboard is much lower

If public score is below:

```text
0.94
```

Recommended action:

```text
Treat this as a distribution or evaluation mismatch, not a model-capacity problem.
```

Likely issues to investigate:

```text
Id alignment mismatch
Whitespace handling mismatch
Unicode/code-point interpretation mismatch
Unexpected rule for one-character words
Submission uploaded from the wrong CSV
```

Do not jump straight to transformer fine-tuning until these are ruled out.

## Safe next experiments if needed

Run only if leaderboard feedback justifies more work:

```text
1. Generate a no-whitespace-boundary variant.
2. Generate a conservative alpha/digit fallback variant.
3. Generate a dictionary-only variant without fallback_run_bonus.
4. Try a small CRF/SGD challenger only if the above variants suggest systematic pattern errors.
```

Promotion rule:

```text
Promote a new submission only if it has a clear reason and either improves a
holdout metric or explains a leaderboard gap.
```

## What not to do

Avoid:

```text
Blindly tuning to the public leaderboard
Training large transformer models without a specific observed failure mode
Using third-party APIs
Adding private datasets
Changing the validated final CSV unless the new file is re-audited
```
