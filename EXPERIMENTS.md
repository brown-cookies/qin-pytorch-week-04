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

## Diagnosis 1: linear and bag models overfit

**Symptom**

Training loss kept falling while validation loss rose, and validation F1 at the
last epoch (30) was well below the best epoch.

| Model | Seed | Best F1 | Last F1 | Drop |
|---|---|---|---|---|
| Linear | 1 | 0.9179 | 0.8848 | 0.0331 |
| Linear | 2 | 0.9187 | 0.8837 | 0.0350 |
| Linear | 3 | 0.9185 | 0.8826 | 0.0359 |
| Bag | 1 | 0.9147 | 0.8728 | 0.0419 |
| Bag | 2 | 0.9155 | 0.8721 | 0.0434 |
| Bag | 3 | 0.9163 | 0.8721 | 0.0442 |

**Suspected area:** training hyperparameters.

**Hypothesis:** lr=0.001 over 30 epochs trains far past the point where the
models stop generalizing.

### Trial 1: lr=0.001, 10 epochs

**Change:** learning rate 0.01 to 0.001 and epochs 30 to 10. Both were changed
together, so their effects cannot be separated.

| Model | Seed | Best F1 | Best epoch | Last F1 | Drop |
|---|---|---|---|---|---|
| Linear | 1 | 0.9190 | 10 | 0.9190 | 0.0000 |
| Linear | 2 | 0.9193 | 10 | 0.9193 | 0.0000 |
| Linear | 3 | 0.9187 | 9 | 0.9185 | 0.0002 |
| Bag | 1 | 0.9133 | 10 | 0.9133 | 0.0000 |
| Bag | 2 | 0.9161 | 10 | 0.9161 | 0.0000 |
| Bag | 3 | 0.9153 | 9 | 0.9151 | 0.0002 |

**Result**
- Validation loss fell at every epoch in all six runs.
- The late-epoch drop in F1 is gone.
- Mean best F1 barely changed
- Linear stayed ahead of bag by 0.0041.

**Decision:** keep lr=0.001 and 10 epochs. This fixes the overfitting but does
not improve the best score. Validation loss was still falling at epoch 10, so a
little more training might help.

## Run 3: Dropout on the linear and bag-of-embeddings models

**What changed**
- Added `nn.Dropout(p=0.1)` to the word counts in the linear model and to the
  averaged embedding in the bag model.

**Why**
- Trial 1 removed the late-epoch F1 drop but did not clearly raise the best F1.
  This run tests whether dropout improves it.

**What happened**
- Linear: mean F1 0.9190 to 0.9187 (−0.0003).
- Bag: mean F1 0.9149 to 0.9147 (−0.0002).
- Neither change is meaningful given the variation between seeds.
- Linear stayed ahead of bag by 0.0040.

**Validation results across three seeds (best checkpoint)**

| Model | Seed | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Linear | 1 | 0.9195 | 0.9187 | 0.9186 | 0.9186 |
| Linear | 2 | 0.9197 | 0.9190 | 0.9189 | 0.9188 |
| Linear | 3 | 0.9197 | 0.9190 | 0.9189 | 0.9188 |
| **Linear mean** | | **0.9196** | **0.9189** | **0.9188** | **0.9187** |
| **Linear std** | | 0.0001 | 0.0002 | 0.0002 | 0.0001 |
| Bag | 1 | 0.9144 | 0.9136 | 0.9135 | 0.9134 |
| Bag | 2 | 0.9167 | 0.9160 | 0.9159 | 0.9158 |
| Bag | 3 | 0.9157 | 0.9149 | 0.9148 | 0.9148 |
| **Bag mean** | | **0.9156** | **0.9148** | **0.9147** | **0.9147** |
| **Bag std** | | 0.0012 | 0.0012 | 0.0012 | 0.0012 |

**Decision:** drop dropout for both models. There's no gain after testing it.

## Run 4: Transformer
 
**What changed**
- Added a small transformer encoder: word and position embeddings one single-head self-attention layer, a feed-forward block, and masked mean
  pooling.
 
**Why**
- To test whether a model that can use word order beats the two that ignore it.
 
**What happened**
- It beat the trivial baseline (mean F1 0.1028 → 0.8921).
- It did not beat the simpler models. Against Trial 1, mean F1 was 0.0269 below
  linear (0.8921 vs 0.9190) and 0.0228 below bag (0.8921 vs 0.9149).
- F1 varied more between seeds (0.8890 to 0.8941), but the gaps to the other
  models are much larger than that spread.
- The cause of the gap has not been tested yet.
 
**Validation results across three seeds (best checkpoint)**
 
| Seed | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 1 | 0.8902 | 0.8895 | 0.8892 | 0.8890 |
| 2 | 0.8943 | 0.8937 | 0.8933 | 0.8932 |
| 3 | 0.8952 | 0.8943 | 0.8942 | 0.8941 |
| **Mean** | **0.8932** | **0.8925** | **0.8922** | **0.8921** |
| **Std** | 0.0027 | 0.0026 | 0.0027 | 0.0027 |
