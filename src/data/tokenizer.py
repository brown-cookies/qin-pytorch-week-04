import re


def word_level_tokenizer(text: str) -> list[str]:
    """Split the text by word."""
    text = text.lower().strip()

    return re.findall(r"\b\w+(?:'\w+)?\b|[^\w\s]", text)
