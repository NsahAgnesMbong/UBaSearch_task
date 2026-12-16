from src.index import InvertedIndex
from src.improvement import (
    expand_query,
    search_with_expansion
)


def create_index():

    documents = {
        "1": {
            "title": "Computer networks",
            "abstract": "Computer networks connect computers."
        },
        "2": {
            "title": "Computer communication",
            "abstract": "Communication systems connect networks."
        },
        "3": {
            "title": "Agriculture",
            "abstract": "Agricultural production and farming."
        }
    }

    index = InvertedIndex()
    index.build_index(documents)

    return index


def test_query_expansion():

    index = create_index()

    expanded = expand_query(
        index,
        "computer",
        feedback_documents=2,
        expansion_terms=3
    )

    assert "comput" in expanded


def test_search_with_expansion():

    index = create_index()

    result = search_with_expansion(
        index,
        "computer",
        top_k=2
    )

    assert "expanded_query" in result
    assert "results" in result
    assert len(result["results"]) <= 2