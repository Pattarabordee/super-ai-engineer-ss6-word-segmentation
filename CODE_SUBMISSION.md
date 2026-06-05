# Code Submission Notes

Use these files as the code package for the hackathon submission:

```text
scripts/ws_pipeline.py
requirements.txt
SUBMISSION_RUNBOOK.md
FINAL_AUDIT.md
POST_SUBMIT_PLAYBOOK.md
experiments/ws_experiments.md
```

## Reproduce the recommended CSV

Run from the project root:

```powershell
python -m pip install -r requirements.txt
python scripts/ws_pipeline.py train --stage dictionary --train-splits train,validation,test --eval-split none --model-out models/ws/dictionary_best_final.joblib
python scripts/ws_pipeline.py predict --model models/ws/dictionary_best_final.joblib --output submissions/submission_best.csv
```

## Required local data

The pipeline expects these local files to exist:

```text
data/lst20/train.jsonl
data/lst20/validation.jsonl
data/lst20/test.jsonl
ws_test.txt
ws_sample_submission.csv
```

## Recommended leaderboard file

Submit this CSV:

```text
submissions/submission_best.csv
```

## Compliance note

The final pipeline uses only LST20 and the provided hackathon files. It does not
call third-party APIs or use private datasets.
