
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


def download_nltk_resources():
    """Download the English stop-word dataset if needed."""

    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)


download_nltk_resources()

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def tokenize(text):
    """Convert text into individual word tokens."""

    return re.findall(r"[a-z0-9]+", text.lower())


def lowercase(text):
    """Convert text to lowercase."""

    return text.lower()


def remove_stopwords(tokens):
    """Remove common English stop words."""

    return [
        token for token in tokens
        if token not in STOP_WORDS
    ]


def stem_tokens(tokens):
    """Apply Porter stemming."""

    return [
        STEMMER.stem(token)
        for token in tokens
    ]


def preprocess(text, use_stemming=True):
    """
    Complete text-processing pipeline.
    """

    text = lowercase(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)

    if use_stemming:
        tokens = stem_tokens(tokens)

    return tokens
