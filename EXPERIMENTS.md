# Experiment log

## Training config

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Loss | Cross-entropy |
| Learning rate | 0.01 |
| Weight decay | 0.01 |
| Batch size | 512 |
| Epochs | 30 |
| Min word frequency | 2 |
| Max length | 100 tokens |
| Best checkpoint by | Validation F1 |
| Run seeds | 1, 2, 3 |
| Split seed | 76 |

## Trivial baseline (most-frequent class)

Every model below has to beat this. It always predicts the most common training class.

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.2587 | 0.0647 | 0.2500 | 0.1028 |

## Run 1: linear model on word counts

**What changed**
- Added a linear model that counts words. 

**Why**
- To establish a reference point for the other two upcoming models implementation.

**What happened**
- It did far better than the baseline: mean F1 went from 0.1028 to 0.9184.
- The three seeds gave very close results (F1 from 0.9179 to 0.9187).

**Validation results across three seeds**

| Seed | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 1 | 0.9187 | 0.9179 | 0.9179 | 0.9179 |
| 2 | 0.9196 | 0.9189 | 0.9188 | 0.9187 |
| 3 | 0.9193 | 0.9188 | 0.9185 | 0.9185 |
| **Mean** | **0.9192** | **0.9185** | **0.9184** | **0.9184** |
| **Std** | 0.0005 | 0.0006 | 0.0005 | 0.0004 |
