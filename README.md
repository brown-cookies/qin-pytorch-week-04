# Week 4: does the model read the text, or just count the words?

## Recommendatation

## Table of Contents

## Problem

## Dataset

## Reproducibility

```bash

```

## Validation Results across three seeds

## Released Checkpoint: Test Result

## Model Cost

## Error Analysis

## Diagnosis

## Leakage Audit

Near-copies (TF-IDF cosine >= 0.9, text cleaned, case ignored) can let a model
"remember" test articles, so I checked for them before splitting.

| Check | Rows |
|---|---:|
| raw train | 120,000 |
| raw test | 7,600 |
| train rows removed: exact copy of a test text | 13 |
| train rows removed: near-copy of a test text | 1,150 |
| train rows removed: exact duplicate of a train row | 172 |
| train rows removed: near-duplicate of a train row | 7,483 |
| test rows removed: exact duplicate | 0 |
| test rows removed: near-duplicate | 41 |
| final train | 111,182 |
| final test | 7,559 |

Exact matching found nothing, yet 852 test rows (11.2%) had a near-copy in train.

Limits: paraphrases are not detected. The test set was deduplicated, so scores
are not directly comparable to published results.

Reproduce: `python -m scripts.audit_leakage`

## Preprocessing Audit

## Ai Usage