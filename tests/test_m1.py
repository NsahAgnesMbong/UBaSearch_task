
from src.textproc import (
    tokenize,
    lowercase,
    remove_stopwords,
    stem_tokens,
    preprocess
)


def test_lowercase():
    assert lowercase("HELLO WORLD") == "hello world"


def test_tokenize():
    assert tokenize("Hello World!") == ["hello", "world"]


def test_stopword_removal():
    result = remove_stopwords(["the", "computer", "is", "fast"])
    assert result == ["computer", "fast"]


def test_stemming():
    result = stem_tokens(["playing", "played"])
    assert result == ["play", "play"]


def test_preprocessing():
    result = preprocess("The students are studying networks")
    assert "the" not in result
    assert "student" in result
    assert "network" in result
