# Thai Word Segmentation Pipeline — Super AI Engineer Season 6

## ภาพรวม

โปรเจกต์นี้เป็นการแก้ปัญหา **การตัดคำภาษาไทย (Thai Word Segmentation)** ในระดับตัวอักษร (character-level) โดยใช้ชุดข้อมูล LST20 corpus ผลลัพธ์คือ BIO labels (`B_WORD`, `I_WORD`, `E_WORD`) สำหรับทุกตัวอักษรที่ไม่ใช่ช่องว่าง

**Validation Macro F1: 0.9716 | Test Holdout Macro F1: 0.9733**

---

## สถาปัตยกรรม Pipeline

```
LST20 JSONL
    │
    ▼
[1] Data Preparation
    │  scripts/ws_pipeline.py prepare
    │  แปลง token-level → character-level BIO labels
    ▼
data/processed/ws/{train,validation,test}.jsonl
    │
    ▼
[2] Model Training
    │  scripts/ws_pipeline.py train --stage dictionary
    │  สร้าง Word Dictionary + Trie จาก training corpus
    ▼
models/ws/dictionary_best_final.joblib
    │
    ▼
[3] Prediction
    │  scripts/ws_pipeline.py predict
    │  DP Decoder ทำนาย BIO labels บน ws_test.txt
    ▼
submissions/submission_best.csv
    │
    ▼
[4] Validation
    │  scripts/ws_validate_submission.py
    │  ตรวจสอบความถูกต้องก่อน submit
    ▼
submission.csv  ← Kaggle submission
```

---

## ขั้นตอนที่ 1 — Data Preparation

### คำสั่ง

```powershell
python scripts/ws_pipeline.py prepare `
  --input-dir data/lst20 `
  --output-dir data/processed/ws `
  --splits train validation test
```

### สิ่งที่เกิดขึ้น

| Step | รายละเอียด |
|------|-----------|
| อ่าน JSONL | อ่านไฟล์ `train.jsonl`, `validation.jsonl`, `test.jsonl` จาก `data/lst20/` |
| แปลง tokens | แต่ละ token (คำ) → sequence ของ BIO labels ตามความยาว |
| กฎ BIO | คำ 1 ตัวอักษร = `B_WORD`, คำ 2 ตัว = `B_WORD E_WORD`, คำ 3+ ตัว = `B_WORD I_WORD... E_WORD` |
| บันทึก | เขียน character-level JSONL ลง `data/processed/ws/` |

### สถิติข้อมูล

| Split | จำนวน Documents |
|-------|----------------|
| Train | 63,310 |
| Validation | 5,620 |
| Test | 5,250 |

---

## ขั้นตอนที่ 2 — Model Training

### คำสั่ง (Best Configuration)

```powershell
python scripts/ws_pipeline.py train `
  --stage dictionary `
  --train-splits train,validation,test `
  --eval-split none `
  --model-out models/ws/dictionary_best_final.joblib `
  --max-word-len 80 `
  --dict-bonus -12.0 `
  --word-len-bonus 0.25 `
  --unk-penalty -8.0 `
  --fallback-run-bonus 0.5
```

### Algorithm: Dictionary Dynamic Programming + Trie

อัลกอริทึมหลักคือ **Viterbi-style Dynamic Programming** บน word dictionary ที่สร้างจาก corpus

#### ขั้นตอนการ Train

```
1. นับความถี่คำ (word frequency) จาก training splits
   → ครอบคลุม max_word_len = 80 ตัวอักษร

2. สร้าง Score Trie สำหรับแต่ละคำ
   score(word) = log(freq + 1) + dict_bonus + word_len_bonus × len(word)
   dict_bonus     = -12.0   ← ลงโทษ unknown words
   word_len_bonus =  0.25   ← reward คำยาว (ลด over-segmentation)

3. บันทึก model bundle = {trie, dictionary, hyperparameters}
   → models/ws/dictionary_best_final.joblib
```

#### Hyperparameters ที่ดีที่สุด

| Parameter | ค่า | บทบาท |
|-----------|-----|-------|
| `dict_bonus` | -12.0 | ลงโทษ sequences ที่ไม่อยู่ใน dictionary |
| `word_len_bonus` | 0.25 | ให้คะแนนพิเศษคำยาว เพื่อลดการตัดมากเกินไป |
| `unk_penalty` | -8.0 | ลงโทษ fallback characters ที่ไม่รู้จัก |
| `fallback_run_bonus` | 0.5 | reward การรวม alpha/digit ติดกันเป็น group |
| `max_word_len` | 80 | ความยาวคำสูงสุดในการ decode |

### การเปรียบเทียบ Model

| Stage | Validation Macro F1 | เหตุผลที่เลือก/ไม่เลือก |
|-------|--------------------|-----------------------|
| **Dictionary DP** | **0.9716** | ✅ ดีที่สุด, เร็ว, ตีความได้ |
| SGD Classifier | 0.9386 | ❌ F1 ต่ำกว่า, ต้องการ feature engineering |
| Hybrid (Dict+SGD) | 0.9386 | ❌ ซับซ้อนกว่าโดยไม่ได้ประสิทธิภาพเพิ่ม |

---

## ขั้นตอนที่ 3 — Prediction

### คำสั่ง

```powershell
python scripts/ws_pipeline.py predict `
  --model models/ws/dictionary_best_final.joblib `
  --output submissions/submission_best.csv
```

### Algorithm: DP Decoder บน ws_test.txt

```
สำหรับแต่ละ "chunk" (ข้อความระหว่างช่องว่าง):
  1. ใช้ Trie ค้นหาคำที่เป็นไปได้ทุกคำ ณ แต่ละตำแหน่ง
  2. DP หา sequence of words ที่มี total score สูงสุด
  3. Backtrack → แปลง word lengths เป็น BIO labels

กฎพิเศษสำหรับภาษาไทย:
  - Thai combining marks (Unicode category M*) → ต่อท้าย base character
  - Alpha/digit runs → รวมเป็น fallback word เดียว
  - Whitespace → hard boundary, ไม่รวมใน submission

ตรวจสอบ BIO transitions:
  - แต่ละ chunk ต้องเริ่มด้วย B_WORD
  - I_WORD/E_WORD ต้องตามหลัง B_WORD หรือ I_WORD
  - I_WORD ไม่สามารถเป็น label สุดท้ายของ chunk
```

### Output Format

```csv
Id,Predicted
1,B_WORD
2,I_WORD
3,E_WORD
4,B_WORD
5,E_WORD
...
37248,E_WORD
```

| สถิติ | ค่า |
|-------|-----|
| จำนวน rows | 35,182 |
| Id สุดท้าย | 37,248 |
| Blank predictions | 0 |
| Invalid BIO transitions | 0 |
| ขนาดไฟล์ | ~482 KB |

---

## ขั้นตอนที่ 4 — Validation

### คำสั่ง

```powershell
python scripts/ws_validate_submission.py --submission submission.csv
```

### Validation Checks

| Check | เกณฑ์ |
|-------|-------|
| Row count | ต้องเท่ากับ 35,182 พอดี |
| Id alignment | ต้องตรงกับตำแหน่ง non-whitespace ใน ws_test.txt |
| Last Id | ต้องเท่ากับ 37,248 |
| Valid labels | เฉพาะ `B_WORD`, `I_WORD`, `E_WORD` |
| Blank predictions | ต้องเป็น 0 |
| BIO transitions | ต้อง valid ทุก transition |

---

## คำสั่งสรุปทั้ง Pipeline

```powershell
# 1. เตรียมข้อมูล
python scripts/ws_pipeline.py prepare

# 2. Train model
python scripts/ws_pipeline.py train `
  --stage dictionary `
  --train-splits train,validation,test `
  --eval-split none `
  --model-out models/ws/dictionary_best_final.joblib

# 3. สร้าง submission
python scripts/ws_pipeline.py predict `
  --model models/ws/dictionary_best_final.joblib `
  --output submissions/submission_best.csv

# 4. ตรวจสอบ
python scripts/ws_validate_submission.py --submission submission.csv
```

---

## โครงสร้างไฟล์สำคัญ

```
super-ai-engineer-ss-6-word-segmentation/
├── scripts/
│   ├── ws_pipeline.py              ← Pipeline หลัก (prepare/train/predict)
│   ├── ws_validate_submission.py   ← ตรวจสอบ submission
│   ├── ws_error_analysis.py        ← วิเคราะห์ error
│   ├── ws_generate_variants.py     ← สร้าง variant submissions
│   └── ws_optuna_patch_tune.py     ← Hyperparameter tuning
│
├── data/
│   ├── lst20/                      ← LST20 corpus (JSONL)
│   └── processed/ws/               ← Character-level labels (output)
│
├── models/ws/
│   └── dictionary_best_final.joblib ← Best model
│
├── submissions/
│   └── submission_best.csv         ← Best submission
│
├── experiments/
│   ├── ws_experiments.md           ← Experiment ledger
│   └── leaderboard_ledger.csv      ← Leaderboard history
│
├── ws_test.txt                     ← Test data (37,248 chars)
└── submission.csv                  ← Kaggle submission copy
```

---

## Dependencies

```
numpy
scikit-learn
```

ติดตั้งด้วย:
```powershell
pip install -r requirements.txt
```

---

## ผลลัพธ์สุดท้าย

| Metric | ค่า |
|--------|-----|
| Validation Macro F1 | 0.9716 |
| Test Holdout Macro F1 | 0.9733 |
| B_WORD F1 | 0.9653 |
| I_WORD F1 | 0.9738 |
| E_WORD F1 | 0.9667 |
| Model size | ~1.5 MB |
| Prediction time | < 1 นาที |

---

## เหตุผลที่เลือก Dictionary DP

1. **F1 สูงสุด** — 0.9716 vs 0.9386 ของ SGD
2. **เร็วและเบา** — ไม่ต้องการ GPU, รันได้บน CPU ธรรมดา
3. **ตีความได้** — รู้ว่าทำไมตัดคำแต่ละคำ
4. **Reproducible** — ผลลัพธ์เหมือนกันทุกครั้ง (deterministic)
5. **Dependencies น้อย** — ใช้แค่ numpy + scikit-learn
