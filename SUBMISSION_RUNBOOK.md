# Thai Word Segmentation Submission Runbook

## Recommended submission

Submit this file:

```text
submissions/submission_best.csv
```

This is the current best cost-effective artifact. It is produced by a dictionary
dynamic-programming decoder with a small alpha/digit fallback-run rule. This
keeps the solution legal, fast, and simple enough to debug.

## Evidence

Current measured holdout scores:

```text
Validation holdout Macro F1: 0.971627
Test holdout Macro F1:       0.973322
```

Known rejected challenger:

```text
Hybrid SGD 500k Macro F1:    0.938571
```

Decision: keep the dictionary decoder as the promoted solution. The hybrid path
is slower and worse under the current evidence, so pushing it further is not
cost-effective yet.

## Reproduce the final submission

Run from the project root:

```powershell
python scripts/ws_pipeline.py train --stage dictionary --train-splits train,validation,test --eval-split none --model-out models/ws/dictionary_best_final.joblib
python scripts/ws_pipeline.py predict --model models/ws/dictionary_best_final.joblib --output submissions/submission_best.csv
```

The predict command validates:

```text
35182 rows
Ids match non-whitespace positions from ws_test.txt
last Id is 37248
no blank predictions
labels are only B_WORD, I_WORD, E_WORD
```

## Competition constraints

Keep these constraints intact:

```text
Use only allowed data: LST20 + provided hackathon files
Do not use third-party APIs
Do not use private datasets
Do not tune blindly on public leaderboard feedback
```

## When to try another approach

Only try a heavier model if one of these is true:

```text
Public leaderboard is materially below local holdout expectation
A small bounded experiment beats 0.973 Macro F1 on a true holdout
There is enough time for a clean GPU/Colab transformer run and validation
```

Otherwise, submit the current file and avoid over-engineering.
