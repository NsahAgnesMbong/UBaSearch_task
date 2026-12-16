import math


def precision_at_k(ranked_docs, relevance, k=10):

    if k <= 0:
        return 0.0

    relevant_count = 0

    for doc_id in ranked_docs[:k]:

        if relevance.get(str(doc_id), 0) > 0:
            relevant_count += 1

    return relevant_count / k


def average_precision(ranked_docs, relevance):

    total_relevant = sum(
        1
        for grade in relevance.values()
        if grade > 0
    )

    if total_relevant == 0:
        return 0.0

    relevant_found = 0
    precision_sum = 0.0

    for position, doc_id in enumerate(ranked_docs, start=1):

        if relevance.get(str(doc_id), 0) > 0:

            relevant_found += 1

            precision_sum += relevant_found / position

    return precision_sum / total_relevant


def dcg_at_k(ranked_docs, relevance, k=10):

    score = 0.0

    for position, doc_id in enumerate(ranked_docs[:k], start=1):

        grade = relevance.get(str(doc_id), 0)

        gain = (2 ** grade) - 1

        discount = math.log2(position + 1)

        score += gain / discount

    return score


def ndcg_at_k(ranked_docs, relevance, k=10):

    actual_dcg = dcg_at_k(
        ranked_docs,
        relevance,
        k
    )

    ideal_grades = sorted(
        relevance.values(),
        reverse=True
    )

    ideal_docs = [
        str(index)
        for index in range(len(ideal_grades))
    ]

    ideal_relevance = {
        doc_id: grade
        for doc_id, grade in zip(ideal_docs, ideal_grades)
    }

    ideal_dcg = 0.0

    for position, grade in enumerate(ideal_grades[:k], start=1):

        gain = (2 ** grade) - 1

        ideal_dcg += gain / math.log2(position + 1)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def evaluate_query(ranked_docs, relevance):

    return {
        "P@10": precision_at_k(ranked_docs, relevance, 10),
        "AP": average_precision(ranked_docs, relevance),
        "nDCG@10": ndcg_at_k(ranked_docs, relevance, 10)
    }


def evaluate_collection(all_results, all_relevance):

    query_count = len(all_results)

    if query_count == 0:
        return {
            "P@10": 0.0,
            "MAP": 0.0,
            "nDCG@10": 0.0
        }

    total_precision = 0.0
    total_ap = 0.0
    total_ndcg = 0.0

    for query_id, ranked_docs in all_results.items():

        relevance = all_relevance.get(
            str(query_id),
            {}
        )

        metrics = evaluate_query(
            ranked_docs,
            relevance
        )

        total_precision += metrics["P@10"]
        total_ap += metrics["AP"]
        total_ndcg += metrics["nDCG@10"]

    return {
        "P@10": total_precision / query_count,
        "MAP": total_ap / query_count,
        "nDCG@10": total_ndcg / query_count
    }