from collections import Counter

PAD = "<pad>"
UNK = "<unk>"
PAD_ID = 0
UNK_ID = 1
SPECIALS = [PAD, UNK]


class Vocabulary:
    def __init__(self, tokens):
        tokens = list(tokens)

        if tokens[:len(SPECIALS)] != SPECIALS:
            raise ValueError(f"Vocabulary must start with specials {SPECIALS}")

        if len(tokens) != len(set(tokens)):
            raise ValueError("Vocabulary contains duplicate tokens")

        self._tokens = tokens.copy()
        self._vocabulary_map = {
            token: i for i, token in enumerate(self._tokens)
        }

    def __len__(self):
        return len(self._tokens)

    def token_to_id(self, token):
        return self._vocabulary_map.get(token, UNK_ID)

    def id_to_token(self, idx):
        if idx < 0:
            raise IndexError("No negative idx")

        return self._tokens[idx]

    def encode_tokens(self, tokens):
        return [self.token_to_id(token) for token in tokens]

    # for checkpoint
    def to_dict(self):
        return {"tokens": self._tokens.copy()}

    @classmethod
    def from_dict(cls, meta):
        if meta["tokens"] is None:
            raise ValueError("Tokens does not exist in checkpoint meta")

        return cls(meta["tokens"])


def build_vocabulary(texts, tokenizer, min_freq):
    if min_freq < 1:
        raise ValueError(
            f"min_freq should be equal or greater than 2: {min_freq}")

    counts = Counter()

    for text in texts:
        counts.update(tokenizer(text))

    vocabulary_map = [
        (token, count) for token, count in counts.items()
        if count >= min_freq and token not in SPECIALS
    ]
    vocabulary_map.sort(key=lambda x: (-x[1], x[0]))

    tokens = SPECIALS + [token for token, _ in vocabulary_map]

    return Vocabulary(tokens)
