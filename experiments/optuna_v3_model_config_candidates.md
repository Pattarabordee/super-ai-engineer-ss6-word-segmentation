# Optuna V3 model config candidates

Use these only if the Optuna rerank submissions do not improve `v3_patch_top330 = 0.96721`.

The goal is to create new V3 correction sources, then run `scripts/ws_v3_patch_blend.py` against each new guarded candidate.

| Order | Purpose | Command |
| --- | --- | --- |
| 1 | Different seed, same fast budget | `python scripts\ws_v3_char_model.py --max-final-train-chars 800000 --feature-word-len 0 --batch-size 20000 --progress-every 200000 --seed 7 --alpha 1e-6 --final-model models\ws\v3_char_final_seed7_a1e6_800k.joblib final` |
| 2 | Slightly stronger regularization | `python scripts\ws_v3_char_model.py --max-final-train-chars 800000 --feature-word-len 0 --batch-size 20000 --progress-every 200000 --seed 99 --alpha 3e-6 --final-model models\ws\v3_char_final_seed99_a3e6_800k.joblib final` |
| 3 | Larger training budget | `python scripts\ws_v3_char_model.py --max-final-train-chars 1500000 --feature-word-len 0 --batch-size 20000 --progress-every 300000 --seed 202 --alpha 2e-6 --final-model models\ws\v3_char_final_seed202_a2e6_1500k.joblib final` |
| 4 | Class-weight test | `python scripts\ws_v3_char_model.py --max-final-train-chars 800000 --feature-word-len 0 --batch-size 20000 --progress-every 200000 --seed 42 --alpha 2e-6 --use-class-weight --final-model models\ws\v3_char_final_seed42_a2e6_cw_800k.joblib final` |
| 5 | Richer dictionary feature test | `python scripts\ws_v3_char_model.py --max-final-train-chars 500000 --feature-word-len 8 --batch-size 20000 --progress-every 200000 --seed 42 --alpha 2e-6 --final-model models\ws\v3_char_final_seed42_a2e6_fw8_500k.joblib final` |

Stop rule: train only one config at a time, submit only low-diff patch blends from it, and stop the model axis if the first two generated patch blends do not beat `0.96721`.
