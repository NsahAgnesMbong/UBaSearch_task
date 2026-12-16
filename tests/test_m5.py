from src.metrics import (
    precision_at_k,
    average_precision,
    ndcg_at_k
)


def test_precision_at_10():

    ranked_docs = ["1", "2", "3", "4"]

    relevance = {
        "1": 1,
        "2": 0,
        "3": 2,
        "4": 0
    }

    score = precision_at_k(
        ranked_docs,
        relevance,
        k=4
    )

    assert score == 0.5


def test_average_precision():

    ranked_docs = ["1", "2", "3"]

    relevance = {
        "1": 1,
        "2": 0,
        "3": 1
    }

    score = average_precision(
        ranked_docs,
        relevance
    )

    assert score > 0


def test_ndcg():

    ranked_docs = ["1", "2", "3"]

    relevance = {
        "1": 2,
        "2": 1,
        "3": 0
    }

    score = ndcg_at_k(
        ranked_docs,
        relevance,
        k=3
    )

    assert 0 <= score <= 1