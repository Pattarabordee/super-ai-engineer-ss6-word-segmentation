# Hackathon Runbook: Thai Word Segmentation

## Final submission

Use this file for Kaggle submission:

```text
submission.csv
```

`submission.csv` is an exact root-level copy of `submissions/submission_best_dictionary.csv`.
The checksum and winning config are recorded in `SUBMISSION_MANIFEST.json`.

Validation evidence from LST20 validation:

```text
Macro F1: 0.970015
Rows in submission: 35,182
Last Id: 37,248
Blank predictions: 0
Invalid transitions: 0
```

## Winning approach

CPU-first dictionary dynamic programming decoder with whitespace as a hard prediction boundary, alpha/digit fallback-run grouping, and Thai combining-mark attachment.

```text
stage: dictionary
max_word_len: 80
dict_bonus: -12.0
word_len_bonus: 0.25
unk_penalty: -8.0
fallback_run_bonus: 0.5
final training splits: train + validation + test
```

Why this is the promoted approach:

- It uses only the official LST20 training corpus and local computation.
- It avoids third-party APIs and private datasets.
- It is much simpler and cheaper than a CPU-only transformer/SGD stack.
- It improved validation Macro F1 from 0.677624 to 0.970015.
- It treats whitespace in `ws_test.txt` as a hard word-boundary clue while still omitting whitespace rows from the CSV.
- It groups unknown Latin/digit runs and prevents Thai combining marks from starting fallback words.

## Rerun commands

Create processed char labels:

```powershell
python scripts/ws_pipeline.py prepare
```

Train validation model:

```powershell
python scripts/ws_pipeline.py train --stage dictionary --train-splits train --eval-split validation --model-out models/ws/dictionary_tuned_fallback_mark.joblib
```

Train final model on all LST20 splits:

```powershell
python scripts/ws_pipeline.py train --stage dictionary --train-splits train,validation,test --eval-split none --model-out models/ws/dictionary_best_final.joblib
```

Generate final submission:

```powershell
python scripts/ws_pipeline.py predict
```

Validate final submission before upload:

```powershell
python scripts/ws_validate_submission.py --submission submission.csv
```

Optional error analysis:

```powershell
python scripts/ws_error_analysis.py --model models/ws/dictionary_tuned_fallback_mark.joblib --output models/ws/error_analysis_validation_fallback_mark.csv
```

## Notes

- Kaggle rows exclude whitespace, but Id values remain original 1-based positions in `ws_test.txt`.
- The pipeline validates row count, Id alignment, blank predictions, and allowed labels before accepting a submission.
- Heavier `sgd` and `hybrid` modes are available in the script, but are not promoted because the tuned dictionary decoder is already strong and more cost-effective on this CPU-first setup.
