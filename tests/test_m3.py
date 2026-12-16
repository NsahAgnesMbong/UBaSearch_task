from src.index import InvertedIndex


def create_index():

    documents = {
        "1": {
            "title": "Computer network",
            "abstract": "A computer network connects devices."
        },
        "2": {
            "title": "Computer system",
            "abstract": "A computer system processes data."
        },
        "3": {
            "title": "Network security",
            "abstract": "Network security protects systems."
        }
    }

    index = InvertedIndex()
    index.build_index(documents)

    return index


def test_and_search():

    index = create_index()

    results = index.boolean_search("computer AND network")

    assert "1" in results
    assert "2" not in results


def test_or_search():

    index = create_index()

    results = index.boolean_search("computer OR network")

    assert results == {"1", "2", "3"}


def test_not_search():

    index = create_index()

    results = index.boolean_search("computer AND NOT network")

    assert results == {"2"}


def test_phrase_search():

    index = create_index()

    results = index.phrase_search("computer network")

    assert "1" in results
    assert "2" not in results