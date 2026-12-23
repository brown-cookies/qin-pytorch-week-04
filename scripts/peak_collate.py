import textwrap

from src.config import get_config
from src.data.pipeline import load_data
from src.data.preprocessor import Preprocessor
from src.data.split import split_train_val_test
from src.loader import _collate

MAX_LENGTH = 30


def show(title, values):
    print(f"\n{title} ({len(values)}):")
    print(textwrap.fill(str(values), width=70))


cfg = get_config()
split = split_train_val_test(
    data=load_data(cfg.dataset_root), split_path=cfg.split_path)

pre = Preprocessor(cfg.min_freq, MAX_LENGTH).build_vocabulary(
    text for text, _ in split.train)

sample = [split.val[i] for i in range(cfg.batch_size)]
sample.sort(key=lambda item: len(pre.tokenizer(item[0])))
batch = [sample[0], sample[len(sample) // 2], sample[-1]]

X, y = _collate(batch, pre)

for (text, label), row in zip(batch, X.tolist()):
    ids = pre.transform(text)
    cut = max(len(ids) - MAX_LENGTH, 0)
    pads = len(row) - (len(ids) - cut)

    print(f"\n{'=' * 70}\n[{split.class_names[label]}]")
    print(textwrap.fill(text, width=70))
    show("BEFORE tokens", pre.tokenizer(text))
    show("BEFORE ids", ids)
    show("AFTER ids", row)
    print(f"\ncut: {cut}, padded: {pads}")

print(f"\nX shape: {tuple(X.shape)}")
print("y:", y.tolist())
