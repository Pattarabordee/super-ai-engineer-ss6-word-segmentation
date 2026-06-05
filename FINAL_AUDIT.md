# Final Audit: Thai Word Segmentation Hackathon

## Ship recommendation

Submit:

```text
submissions/submission_best.csv
```

Current readiness: strong. The solution is legal, reproducible, high-scoring on
local holdouts, and intentionally avoids heavier modeling that did not beat the
promoted baseline.

## Evidence checked

Artifact hashes from the final audit pass:

```text
submissions/submission_best.csv                 sha16=95ef460d6f3732fd
scripts/ws_pipeline.py                          sha16=356d8cf8c98922d2
models/ws/dictionary_best_holdout.metrics.json  sha16=53307b6107adf104
models/ws/dictionary_best_test_holdout.metrics.json sha16=5aaa3df9e589351b
```

Submission validation:

```text
rows: 35182
Ids match non-whitespace positions from ws_test.txt: yes
last Id: 37248
blank predictions: 0
invalid labels: none
```

Local holdout metrics:

```text
Validation holdout Macro F1: 0.9716269266478766
Test holdout Macro F1:       0.9733218671937575
Hybrid 500k Macro F1:        0.938570537554841
```

## Rule compliance

The final pipeline uses only local data and provided files:

```text
data/lst20/*.jsonl
ws_test.txt
ws_sample_submission.csv
```

Static scan of `scripts/ws_pipeline.py` found no use of:

```text
requests
urllib
http:// or https://
load_dataset / datasets imports
socket
aiohttp
```

This keeps the final submission within the stated constraints: no third-party
API and no private dataset.

## Why this is not over-engineered

The promoted solution is dictionary DP with trie acceleration, whitespace hard
boundaries, and a small alpha/digit fallback-run rule.

Heavier modeling was tested and rejected:

```text
Hybrid SGD 500k: 0.938570537554841 Macro F1
Current dictionary decoder: 0.9716269266478766 validation Macro F1
```

`max_word_len` sensitivity was also tested. The difference between `40`, `60`,
`80`, and `128` was at noise level, so no further tuning was promoted.

## Remaining uncertainty

Only leaderboard feedback can prove public/private performance on the hidden
test labels. If leaderboard score is materially below local holdout expectation,
the next cost-effective step is targeted error analysis against the public score
pattern, not a blind model expansion.
