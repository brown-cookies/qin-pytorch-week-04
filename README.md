# Week 4: does the model read the text, or just count the words?

## Recommendatation

## Table of Contents

## Problem

A team receives short pieces of text all day: questions, requests, headlines. Each one has to go to the right
place. Someone has proposed a model that "understands language", and the team wants to know three things before
committing:

1. Does the model actually use word order, or does it just count words?
2. Is that worth what it costs over something simple?
3. Which texts will it get wrong?

To answer, I build a linear model on word counts, a bag-of-embeddings model that ignores word order, and a small
transformer encoder with attention I write myself. All three are trained from scratch and compared with a
trivial baseline on the same split, with their costs, and one is recommended.

Text brings a catch: texts have different lengths, so batches are padded, and the vocabulary is learned from
data. A model that reads the padding, or a vocabulary that sees the test texts, still runs and still gives a
number, just a misleading one. So this project also tests that padding is ignored, and fits the vocabulary on
the training texts only.

## Dataset

[AG News](https://arxiv.org/abs/1509.01626): short news stories (headline and description) in 4 topics.

**Task:** which section does this story belong in? A news site or aggregator could use this to route incoming
stories to the right desk.

| Class ID | Topic |
|---:|---|
| 0 | World |
| 1 | Sports |
| 2 | Business |
| 3 | Sci/Tech |

**Source:** [`fancyzhx/ag_news`](https://huggingface.co/datasets/fancyzhx/ag_news) on Hugging Face, pinned to
revision `eb185aa`. It is downloaded on first use and verified with SHA-256.

**Licence:** AG News has no formal licence. It is provided for research and other non-commercial use, so this
repository does not redistribute it. See [ATTRIBUTION.md](ATTRIBUTION.md).

### Splits
 
| Split | Rows | Where it comes from |
|---|---:|---|
| Train | 94,480 | 85% of the cleaned official train split |
| Validation | 16,673 | 15% of the cleaned official train split, stratified by class |
| Test | 7,600 | official test split, text cleaned, no rows removed |
 
The raw data has 120,000 train and 7,600 test rows. Exact copies and near-copies are removed from train
only, before it is split into train and validation. The official test split is kept whole (see
[Leakage Audit](#leakage-audit)).

## Transformer shapes, layer by layer
 
### Legend
 
| Symbol | Meaning |
|---|---|
| B | Batch size, the number of texts processed together |
| text_length | Number of tokens per text, `X.shape[1]`, at most `preprocessor.max_length` = 100 |
| vocabulary_size | 41,995 |
| n_classes | Number of output classes (4) |
| 128 | Embedding dimension |
 
| Code | Output shape | Formula | Params |
|---|---|---|---|
| `X` | (B, text_length) | n/a | 0 |
| `mask = torch.ne(X, PAD_ID)` | (B, text_length) | n/a | 0 |
| `pos = torch.arange(text_length)` | (text_length) | n/a | 0 |
| `embed = self.embedding(X)` | (B, text_length, 128) | lookup in a (vocabulary_size, 128) table | 128×vocabulary_size |
| `pos_embed = self.pos_embedding(pos)` | (text_length, 128) | lookup in a (100, 128) table | 12,800 |
| `x = self.dropout(embed + pos_embed)` | (B, text_length, 128) | broadcast over B | 0 |
| `query = self.query(x)` | (B, text_length, 128) | 128×128 + 128 | 16,512 |
| `key = self.key(x)` | (B, text_length, 128) | 128×128 + 128 | 16,512 |
| `value = self.value(x)` | (B, text_length, 128) | 128×128 + 128 | 16,512 |
| `k.transpose(-2, -1)` | (B, 128, text_length) | swaps the last two axes | 0 |
| `score` | (B, text_length, text_length) | q @ kᵀ / √128 | 0 |
| `mask.unsqueeze(-2)` | (B, 1, text_length) | broadcasts to `score` | 0 |
| `score.masked_fill(~mask, -inf)` | (B, text_length, text_length) | n/a | 0 |
| `weights = torch.softmax(score, dim=2)` | (B, text_length, text_length) | each row sums to 1 | 0 |
| `out = weights @ v` | (B, text_length, 128) | weighted sum of values | 0 |
| `norm1 = self.norm1(x + out)` | (B, text_length, 128) | 2×128 | 256 |
| `self.ffn[0]`, Linear(128, 256) | (B, text_length, 256) | 128×256 + 256 | 33,024 |
| `self.ffn[1]`, ReLU | (B, text_length, 256) | n/a | 0 |
| `self.ffn[2]`, Linear(256, 128) | (B, text_length, 128) | 256×128 + 128 | 32,896 |
| `norm2 = self.norm2(norm1 + ffn)` | (B, text_length, 128) | 2×128 | 256 |
| `mask.unsqueeze(-1)` | (B, text_length, 1) | broadcasts over the 128 features | 0 |
| `numerator` | (B, 128) | sum of `norm2` over real tokens | 0 |
| `denominator` | (B, 1) | number of real tokens, at least 1 | 0 |
| `average` | (B, 128) | numerator / denominator | 0 |
| `self.net(average)` | (B, n_classes) | 128×4 + 4 | 516 |
 
**Total parameters:** `128 × 41,995 + 129,284 = 5,504,644`

### Why I built it this way
 
1. Why the mask hides key columns, and what handles the padded query rows.
  - The mask hides the paddings in the key dimension, even though they can still calculate attention output, they are ignored in mean mask pooling
2. Why position embeddings, and what the model would lose without them.
  - It uses position embeddings so that the token knows word-order, without it, if the tokens were shuffled, the deciding outcome still the same
3. Why mean pooling over real tokens only.
  - If mean meaning also includes the padding, it dillutes the average vector to a non-usable PAD token which is just a noise to the model

I compare my custom attention against `torch.nn.functional.scaled_dot_product_attention` on the same inputs and
padding mask, using `rtol=0, atol=1e-6` tolenrance. The largest gap was 2.4e-7, which is just order noise.

## Reproducibility

### Quick Setup

Needs [uv](https://docs.astral.sh/uv/). uv reads `.python-version` (Python 3.14) and installs it if needed.
Everything runs on CPU, and a GPU is used automatically if one is available.

```bash
git clone https://github.com/brown-cookies/qin-pytorch-week-04.git
cd qin-pytorch-week-04
```

**Installing dependencies** (same on Windows, Linux and macOS)

```bash
uv sync --locked --extra dev
```

**Running the tests**

```bash
uv run --extra dev python -m pytest
```

AG News is downloaded from Hugging Face on first use, and each file is checked against its SHA-256 digest.

### Re-running

1. **Split.** Makes a validation set from the official train split, stratified by class, and keeps the official
test split for testing. It uses `split_seed` and `val_size_split` from `src/config.py`, so two runs give the
same indices. It writes them to `split.json`, which training and evaluation read.

```bash
uv run python -m src.main split --out split.json
```

2. **Smoke training run.** 1 epoch, batch size 46. It only checks that the training code runs.

```bash
uv run python -m src.main train --model linear --smoke --out runs/smoke
```

3. **Full training and validation scores.** Pick a model with `--model` (`linear`, `bag` or `transformer`).
`--seed 1,2,3` runs those three seeds. The trivial baseline is printed first. Each run writes
`runs/<model>/seed-<seed>/best_run.pt` (best validation F1) and `last_run.pt`, then prints validation metrics.

```bash
uv run python -m src.main run --model linear --seed 1,2,3
```

4. **Evaluate a checkpoint.** The model name, vocabulary and class names are read from the checkpoint itself.
Use `--set val` (default) or `--set test`.

```bash
uv run python -m src.main evaluate --checkpoint runs/linear/seed-1/best_run.pt --metrics-out metrics.json
```

5. **Resume training.** `--resume` takes the path of a checkpoint and restores the weights, optimizer state,
history and epoch. `--out` is where the new checkpoints are saved.

```bash
uv run python -m src.main train --model linear --resume runs/linear/seed-1/last_run.pt --out runs/linear/seed-1
```

## Run Logs

Every run is recorded in [EXPERIMENTS.md](EXPERIMENTS.md). It lists the training
config and the trivial baseline, then one entry per run: what changed, why, what
happened, and the validation scores for seeds 1, 2 and 3. The diagnosis entries
record each problem I found, the change I tested and what I decided.

## Validation Results across three seeds

Scores are the mean ± standard deviation over seeds 1, 2 and 3, using the best
checkpoint by validation F1. Precision, recall and F1 are macro averages.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Trivial baseline | 0.2587 | 0.0647 | 0.2500 | 0.1028 |
| Linear on word counts | 0.9200 ± 0.0003 | 0.9194 ± 0.0004 | 0.9192 ± 0.0003 | 0.9192 ± 0.0003 |
| Bag of embeddings | 0.9170 ± 0.0009 | 0.9162 ± 0.0009 | 0.9161 ± 0.0009 | 0.9161 ± 0.0009 |
| Transformer | 0.9125 ± 0.0011 | 0.9119 ± 0.0015 | 0.9117 ± 0.0012 | 0.9116 ± 0.0012 |

The linear model scores highest: 0.0031 F1 above the bag model and 0.0076
above the transformer.

## Released Checkpoint: Test Result

## Model Cost

Hardware: Ryzen 7 5700X, CPU only

| Model | Trainable params | Total params | Train s/epoch, CPU | Checkpoint size | CPU inference / text |
|---|---:|---:|---:|---:|---:|
| linear | 167,984 | 167,984 | ~4s/epoch | ~2.7 MB | 0.069 ± 0.000 ms |
| bag | 5,375,876 | 5,375,876 | ~5s/epoch | ~65.2 MB | 0.077 ± 0.001 ms |
| transformer | 5,504,644 | 5,504,644 | ~47s/epoch | ~66.8 MB | 0.265 ± 0.011 ms |

## Error Analysis

## Leakage Audit

Near-copies (TF-IDF cosine >= 0.9, text cleaned, case ignored) can let a model
"remember" test articles, so I checked for them before splitting.
 
| Check | Rows |
|---|---:|
| raw train | 120,000 |
| raw test | 7,600 |
| train rows removed: exact copy of a test text | 13 |
| train rows removed: near-copy of a test text | 1,155 |
| train rows removed: exact duplicate of a train row | 172 |
| train rows removed: near-duplicate of a train row | 7,507 |
| final train | 111,153 |
| final test | 7,600 |
 
What is left after cleaning:
 
| Check | Rows |
|---|---:|
| exact duplicates inside train (ignoring case) | 0 |
| exact duplicates inside test (ignoring case) | 0 |
| test texts also in train (ignoring case) | 0 |
| train rows with a near-duplicate (cosine >= 0.9) | 36 |
| test rows with a near-duplicate (cosine >= 0.9) | 85 |
| test rows close to a train row (cosine >= 0.9) | 0 |

**Reproduce**

```bash
uv run python -m scripts.audit_leakage
```

## Preprocessing Audit

All three models (Linear Bag-of-Words, Bag-of-Embeddings, Transformers) are meant to share this pipeline.

| Step | What happens |
|---|---|
| Cleaning | NFKC, decode broken HTML entities, strip tags and backslashes, collapse whitespace |
| Tokenizing | Lowercase, normalize ’ to ', split into words and punctuation |
| Vocabulary | Built from training texts only, `min_freq=2`; `<pad>`=0, `<unk>`=1 |
| Truncation | Keep the first 100 tokens |
| Padding | Pad to the longest text in the batch, at most 100 |

The vocabulary and length settings are saved in each checkpoint, so evaluation
reuses them.

**Reproduce** (shows tokens and IDs for three texts, using a limit of 30 so
that truncation is visible):

```bash
uv run python -m scripts.peak_collate
```

### Vocabulary

Built from 94,480 training texts (4,157,282 tokens, 63,685 unique).

| min_freq | Vocabulary size | Validation OOV |
|---:|---:|---:|
| 1 | 63,687 | 0.58% |
| 2 | 41,995 | 0.94% |
| 3 | 33,536 | 1.27% |
| 5 | 25,583 | 1.85% |

I use `min_freq=2` as default value. It makes the vocabulary 34% smaller than `min_freq=1`
while validation OOV stays under 1%. It also puts `<unk>` into the training
data, so the model can learn from it.

**Reproduce:**

```bash
uv run python -m scripts.check_vocabulary
```

### Length and truncation (training split)

| Measure | Value |
|---|---:|
| Median tokens | 43 |
| 95th / 99th percentile | 63 / 85 |
| Longest text | 209 |
| Texts truncated at 100 | 397 (0.42%) |
| Tokens lost | 10,021 (0.24%) |
| Padding share (batch size 512) | 55.9% |

| Class | Texts truncated |
|---|---:|
| World | 58 (0.24%) |
| Sports | 77 (0.32%) |
| Business | 39 (0.17%) |
| Sci/Tech | 223 (0.96%) |

Truncation is rare, but Sci/Tech accounts for 223 of the 397 cut texts.

Padding is high because one long text widens its whole batch: 88.6% of
batches reach 100 tokens, although the median text has 43.

**Reproduce** (lengths, truncation, padding, then the length histogram):

```bash
uv run python -m scripts.check_truncation
uv run python -m scripts.check_batch_length
uv run python -m scripts.plot_length
```

### Limitations
- Paraphrasere not detected. The test set was deduplicated, so scores
  are not directly comparable to published results.
- Hyphenated words, decimals and abbreviations such as "U.S." are split apart.
- Words below `min_freq` and unseen words all become `<unk>`.
- Anything after token 100 is never seen by the model.

## AI Usage
| File/Function | How it was used |
|---|---|
| `scripts/` | Every scripts is written by AI, used for auditing, checking, taking a look at a single instance of a pipeline |
| `src/data` | Used the previous project template and asked ai to help me refactor it for this specific dataset |
| `src/data/clean` | Searched online what's the best near-duplicate detection to used and implement it with the use of AI, also add caching since every run is too slow |
