from src.data.preprocessing import word_level_tokenizer


def test_empty_string_should_return_empty():
    assert word_level_tokenizer("") == []


def test_simple_sentence():
    assert word_level_tokenizer("lorem ipsum dolor sit amet") == [
        "lorem", "ipsum", "dolor", "sit", "amet"]


def test_sentence_should_be_in_lower_case():
    assert word_level_tokenizer("Lorem IPSUM dolor sIt AMET") == [
        "lorem", "ipsum", "dolor", "sit", "amet"]


def test_leading_trailing_whitespace_should_be_removed():
    assert word_level_tokenizer("  lorem ipsum  ") == ["lorem", "ipsum"]


def test_punctation_should_be_seperated_in_word():
    assert word_level_tokenizer("lorem! ipsum$") == [
        "lorem", "!", "ipsum", "$"]


def test_numbers_are_kept():
    assert word_level_tokenizer("lorem ipsum 5 dolor 1 sit 0 amet 9") == [
        "lorem", "ipsum", "5", "dolor", "1", "sit", "0", "amet", "9"]
