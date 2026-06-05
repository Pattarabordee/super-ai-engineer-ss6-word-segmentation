# Optuna V3 patch submit order

Current best known private score: `v3_patch_top330 = 0.96721`.

Submit in listed order. Stop if the first two do not beat `0.96721` by at least `0.0002`.

| Order | Variant | ZIP | Objective | Diff vs top330 | Diff vs peak | Config |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 1 | `v3_optuna_patch_01` | `artifacts/variants/v3_optuna_patch_01.zip` | 457.5809 | 7 | 335 | `{"applied_diff": 335, "applied_groups": 112, "current_best": "submissions/variants/v3_patch_top330.csv", "length_penalty": 0.037061593963969214, "length_power": 0.024234454977395403, "max_group_len": 999, "min_group_priority": 1.5488577288627492, "min_group_score": 7.648470396059585, "model": "models/ws/v3_char_final_fast800k.joblib", "objective": 457.58086893876134, "patch_target": 335, "total_priority": 6732.395199077743, "total_score": 6942.241979237045}` |
| 2 | `v3_optuna_patch_02` | `artifacts/variants/v3_optuna_patch_02.zip` | 455.8485 | 8 | 338 | `{"applied_diff": 338, "applied_groups": 114, "current_best": "submissions/variants/v3_patch_top330.csv", "length_penalty": 0.035605411421086836, "length_power": 0.06744514379799368, "max_group_len": 999, "min_group_priority": -1.6354244368120554, "min_group_score": 0.9903022272384874, "model": "models/ws/v3_char_final_fast800k.joblib", "objective": 455.84850849504204, "patch_target": 338, "total_priority": 6456.815701204557, "total_score": 7004.411776747884}` |
| 3 | `v3_optuna_patch_03` | `artifacts/variants/v3_optuna_patch_03.zip` | 453.6684 | 5 | 333 | `{"applied_diff": 333, "applied_groups": 111, "current_best": "submissions/variants/v3_patch_top330.csv", "length_penalty": 0.02733994549987546, "length_power": 0.06353941738272038, "max_group_len": 999, "min_group_priority": -1.4955426963973735, "min_group_score": 1.78711505241025, "model": "models/ws/v3_char_final_fast800k.joblib", "objective": 453.6683798104653, "patch_target": 333, "total_priority": 6389.395181271974, "total_score": 6900.795447563152}` |
| 4 | `v3_optuna_patch_04` | `artifacts/variants/v3_optuna_patch_04.zip` | 452.6005 | 11 | 339 | `{"applied_diff": 339, "applied_groups": 114, "current_best": "submissions/variants/v3_patch_top330.csv", "length_penalty": 0.048283950470445355, "length_power": 0.13570106317148523, "max_group_len": 999, "min_group_priority": 0.3087668186818222, "min_group_score": 7.734318490913543, "model": "models/ws/v3_char_final_fast800k.joblib", "objective": 452.60054057318683, "patch_target": 339, "total_priority": 5975.034101165556, "total_score": 7025.1350425848295}` |
| 5 | `v3_optuna_patch_05` | `artifacts/variants/v3_optuna_patch_05.zip` | 450.8434 | 4 | 334 | `{"applied_diff": 334, "applied_groups": 112, "current_best": "submissions/variants/v3_patch_top330.csv", "length_penalty": 0.04091296453602719, "length_power": 0.10678009501418292, "max_group_len": 999, "min_group_priority": 0.04463829342075987, "min_group_score": 6.659422624298353, "model": "models/ws/v3_char_final_fast800k.joblib", "objective": 450.84338786458005, "patch_target": 334, "total_priority": 6087.730229360433, "total_score": 6921.518713400099}` |

Model hyperparameter defaults for the next axis:

- Train additional V3 models only if Optuna rerank does not improve.
- Suggested controlled configs: seeds `7/99/202`, alpha `1e-6/3e-6/8e-6`, max train chars `800k/1.5M`, class weight off first.
