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

## Run 1: Linear model on word counts

**What changed**
- Added a linear model that counts words. 

**Why**
- To establish a reference point for the other two upcoming models implementation.

**What happened**
- It did far better than the baseline: mean F1 went from 0.1028 to 0.9184.
- The three seeds gave very close results (F1 from 0.9179 to 0.9187).

**Validation results across three seeds (best checkpoint)**

| Seed | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 1 | 0.9187 | 0.9179 | 0.9179 | 0.9179 |
| 2 | 0.9196 | 0.9189 | 0.9188 | 0.9187 |
| 3 | 0.9193 | 0.9188 | 0.9185 | 0.9185 |
| **Mean** | **0.9192** | **0.9185** | **0.9184** | **0.9184** |
| **Std** | 0.0005 | 0.0006 | 0.0005 | 0.0004 |

## Run 2: Bag of Embeddings

**What changed**
- Added a model that averages 128-dimensional word embeddings, ignoring padding,
  followed by a linear layer.

**Why**
- To see whether learned word vectors beat word counts when word order is still ignored.

**What happened**
- It beat the trivial baseline by a wide margin (mean F1 0.1028 → 0.9155).
- It did not beat the linear model: mean F1 was 0.0029 lower (0.9155 vs 0.9184),
  with about 32 times as many parameters.

**Validation results across three seeds (best checkpoint)**

| Seed | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 1 | 0.9155 | 0.9151 | 0.9148 | 0.9147 |
| 2 | 0.9162 | 0.9162 | 0.9155 | 0.9155 |
| 3 | 0.9171 | 0.9164 | 0.9163 | 0.9163 |
| **Mean** | **0.9163** | **0.9159** | **0.9155** | **0.9155** |
| **Std** | 0.0008 | 0.0007 | 0.0008 | 0.0008 |
