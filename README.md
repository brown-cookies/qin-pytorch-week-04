# Week 4: does the model read the text, or just count the words?

Dataset: AG News (see [ATTRIBUTION.md](ATTRIBUTION.md); the data is not
redistributed here).

## Commands

```bash

```

`evaluate` rebuilds the model from the checkpoint file alone: architecture
arguments, class names and (later) the tokeniser and vocabulary all travel
inside it.

## Layout

| Path | What it holds |
|:--|:--|
| `src/data/` | download, pipeline, preprocessing, `load_data` (next step) |
| `src/split.py` | stratified split, `split.json` reading and checks |
| `src/model.py` | model registry (`@register_model`) |
| `src/train.py` | plain-PyTorch loop; best checkpoint by validation |
| `src/eval.py`, `src/checkpoint.py`, `src/commands.py` | metrics, checkpoint format, commands |
| `tests/` | offline tests on a tiny synthetic dataset (`tests/toy.py`) |
| `EXPERIMENTS.md` | one entry per run, failed runs included |
