# Code Package Manifest

Include these files when submitting code:

```text
scripts/ws_pipeline.py
requirements.txt
CODE_SUBMISSION.md
SUBMISSION_RUNBOOK.md
FINAL_AUDIT.md
POST_SUBMIT_PLAYBOOK.md
experiments/ws_experiments.md
```

Recommended CSV to upload to Kaggle:

```text
submissions/submission_best.csv
```

Do not include large raw corpus archives unless the platform explicitly asks for
them. The code expects the allowed LST20 JSONL files under:

```text
data/lst20/
```

Minimal dependencies observed in the current environment:

```text
numpy 2.2.6
scikit-learn 1.7.2
```

The final pipeline is local-only and does not call external APIs.
