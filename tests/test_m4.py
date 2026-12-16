from src.index import InvertedIndex
from src.ranking import (
    tfidf_score,
    cosine_similarity,
    bm25_score,
    search_ranked
)


def create_index():

    documents = {
        "1": {
            "title": "Computer networks",
            "abstract": "Computer networks connect computers."
        },
        "2": {
            "title": "Computer security",
            "abstract": "Computer security protects computers."
        },
        "3": {
            "title": "Agriculture",
            "abstract": "Agricultural production and farming."
        }
    }

    index = InvertedIndex()
    index.build_index(documents)

    return index


def test_tfidf():

    index = create_index()

    assert tfidf_score(index, "computer", "1") > 0


def test_cosine():

    index = create_index()

    score = cosine_similarity(index, "computer network", "1")

    assert 0 <= score <= 1


def test_bm25():

    index = create_index()

    assert bm25_score(index, "computer", "1") > 0


def test_ranked_search():

    index = create_index()

    results = search_ranked(
        index,
        "computer network",
        method="bm25",
        top_k=2
    )

    assert len(results) <= 2
    assert results[0]["doc_id"] == "1"