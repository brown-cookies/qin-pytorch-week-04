from src.data.tokenizer import word_level_tokenizer
from src.data.vocabulary import PAD_ID, Vocabulary, build_vocabulary


class Preprocessor:
    def __init__(self, min_freq=2, max_length=100):
        self.min_freq = min_freq
        self.max_length = max_length
        self.tokenizer = word_level_tokenizer
        self.vocabulary = None

    def build_vocabulary(self, train_texts):
        self.vocabulary = build_vocabulary(
            train_texts, self.tokenizer, self.min_freq
        )

        return self

    def transform(self, text):
        if self.vocabulary is None:
            raise RuntimeError("call build_vocabulary() or from_dict() first")

        tokens = self.tokenizer(text)
        token_ids = self.vocabulary.encode_tokens(tokens)

        return token_ids

    def to_dict(self):
        if self.vocabulary is None:
            raise RuntimeError("nothing to save before build_vocabulary()")

        return {
            "min_freq": self.min_freq,
            "max_length": self.max_length,
            "vocabulary": self.vocabulary.to_dict()
        }

    @classmethod
    def from_dict(cls, meta):
        obj = cls(meta["min_freq"], meta["max_length"])
        obj.vocabulary = Vocabulary.from_dict(meta["vocabulary"])
        return obj
