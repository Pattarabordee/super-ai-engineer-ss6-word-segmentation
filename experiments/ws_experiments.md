# Word Segmentation Experiment Ledger

## Current best measured safe variant

- Model: dictionary dynamic programming decoder with trie acceleration
- Training dictionary for holdout evidence: `train,test`
- Holdout split: `validation`
- Metric: Macro F1 over non-whitespace character labels
- Best command:
  ```powershell
  python scripts/ws_pipeline.py train --stage dictionary --train-splits train,test --eval-split validation --model-out models/ws/dictionary_best_holdout.joblib
  ```
- Validation Macro F1: `0.9686004644749809`
- Class F1:
  - `B_WORD`: `0.9652548737876759`
  - `I_WORD`: `0.9738157910314644`
  - `E_WORD`: `0.9667307286058027`

## Submission to use now

- Final model command:
  ```powershell
  python scripts/ws_pipeline.py train --stage dictionary --train-splits train,validation,test --eval-split none --model-out models/ws/dictionary_best_final.joblib
  ```
- Submission command:
  ```powershell
  python scripts/ws_pipeline.py predict --model models/ws/dictionary_best_final.joblib --output submissions/submission_best.csv
  ```
- Submission file: `submissions/submission_best.csv`
- Validation gate passed: `35182` rows, last Id `37248`, no blank predictions, labels only in `B_WORD/I_WORD/E_WORD`

## Variant summary

| Variant | Dictionary splits | Key params | Validation Macro F1 | Decision |
|---|---:|---|---:|---|
| Initial baseline | train | `dict_bonus=3`, `max_word_len=40`, `unk=-8` | `0.677624` | Rejected: over-segments, low I recall |
| Tuned train-only | train | `dict_bonus=-12.75`, `max_word_len=80`, `unk=-10` | `0.967696` | Strong, but not final best |
| Best holdout simulation | train,test | `dict_bonus=-12`, `max_word_len=80`, `unk=-10` | `0.968600` | Promoted |

## Notes

- Uses only LST20 and provided hackathon files; no third-party API or private dataset.
- CPU-first and intentionally avoids transformer fine-tuning until a measured need appears.
- Trie decoder keeps full validation evaluation fast enough for practical tuning.

## Bounded challenger result

- Challenger: `hybrid_500k` (`SGDClassifier` + dictionary DP), trained on first `500000` non-whitespace training characters.
- Command:
  ```powershell
  python scripts/ws_pipeline.py train --stage hybrid --train-splits train --eval-split validation --max-train-chars 500000 --model-out models/ws/hybrid_500k.joblib --progress-every 250000
  ```
- Validation Macro F1: `0.938571`
- Decision: not promoted because it is slower and worse than dictionary best (`0.968600`). This closes the obvious classifier path for now under the "คุ้มค่า / ไม่ over-engineer" constraint.

## Current default decoder promotion

- Feature kept: alpha/digit fallback-run decoding via `fallback_run_bonus`; this is a small decoder rule, not a model-complexity jump.
- Current default parameters:
  - `max_word_len=80`
  - `dict_bonus=-12.0`
  - `word_len_bonus=0.25`
  - `unk_penalty=-8.0`
  - `fallback_run_bonus=0.5`
- Validation holdout command:
  ```powershell
  python scripts/ws_pipeline.py train --stage dictionary --train-splits train,test --eval-split validation --model-out models/ws/dictionary_best_holdout.joblib
  ```
- Validation holdout Macro F1: `0.971627`
- Test holdout command:
  ```powershell
  python scripts/ws_pipeline.py train --stage dictionary --train-splits train,validation --eval-split test --model-out models/ws/dictionary_best_test_holdout.joblib
  ```
- Test holdout Macro F1: `0.973322`
- Final model command:
  ```powershell
  python scripts/ws_pipeline.py train --stage dictionary --train-splits train,validation,test --eval-split none --model-out models/ws/dictionary_best_final.joblib
  ```
- Final submission command:
  ```powershell
  python scripts/ws_pipeline.py predict --model models/ws/dictionary_best_final.joblib --output submissions/submission_best.csv
  ```
- Final submission file: `submissions/submission_best.csv`
- Final validation gate: `35182` rows, IDs match non-whitespace positions, last Id `37248`, no blanks, valid labels only.
