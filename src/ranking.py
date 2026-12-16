import math

from src.textproc import preprocess


def calculate_idf(index, term):

    total_documents = index.total_documents

    document_frequency = index.get_document_frequency(term)

    return math.log(
        (total_documents + 1) / (document_frequency + 1)
    ) + 1


def tfidf_score(index, query, doc_id):

    query_terms = preprocess(
        query,
        use_stemming=index.use_stemming
    )

    doc_id = str(doc_id)

    score = 0.0

    for term in set(query_terms):

        tf = index.get_term_frequency(term, doc_id)

        if tf == 0:
            continue

        idf = calculate_idf(index, term)

        score += tf * idf

    return score


def cosine_similarity(index, query, doc_id):

    query_terms = preprocess(
        query,
        use_stemming=index.use_stemming
    )

    doc_id = str(doc_id)

    if doc_id not in index.documents:
        return 0.0

    query_weights = {}
    document_weights = {}

    for term in set(query_terms):

        query_tf = query_terms.count(term)

        query_weights[term] = (
            query_tf * calculate_idf(index, term)
        )

        document_tf = index.get_term_frequency(term, doc_id)

        if document_tf > 0:

            document_weights[term] = (
                document_tf * calculate_idf(index, term)
            )

    dot_product = sum(
        query_weights[term] * document_weights.get(term, 0)
        for term in query_weights
    )

    query_magnitude = math.sqrt(
        sum(weight ** 2 for weight in query_weights.values())
    )

    document_magnitude = math.sqrt(
        sum(weight ** 2 for weight in document_weights.values())
    )

    if query_magnitude == 0 or document_magnitude == 0:
        return 0.0

    return dot_product / (
        query_magnitude * document_magnitude
    )


def bm25_score(index, query, doc_id, k1=1.5, b=0.75):

    query_terms = preprocess(
        query,
        use_stemming=index.use_stemming
    )

    doc_id = str(doc_id)

    if doc_id not in index.documents:
        return 0.0

    document_length = index.document_lengths[doc_id]

    average_length = (
        sum(index.document_lengths.values())
        / index.total_documents
        if index.total_documents else 0
    )

    if average_length == 0:
        return 0.0

    score = 0.0

    for term in set(query_terms):

        tf = index.get_term_frequency(term, doc_id)

        if tf == 0:
            continue

        df = index.get_document_frequency(term)

        idf = math.log(
            1 + (
                index.total_documents - df + 0.5
            ) / (df + 0.5)
        )

        numerator = tf * (k1 + 1)

        denominator = tf + k1 * (
            1 - b + b * document_length / average_length
        )

        score += idf * numerator / denominator

    return score


def search_ranked(index, query, method="bm25", top_k=10):

    results = []

    scoring_functions = {
        "tfidf": tfidf_score,
        "cosine": cosine_similarity,
        "bm25": bm25_score
    }

    if method not in scoring_functions:
        raise ValueError("Unknown ranking method")

    scoring_function = scoring_functions[method]

    for doc_id in index.documents:

        score = scoring_function(index, query, doc_id)

        if score > 0:

            results.append({
                "doc_id": doc_id,
                "score": score
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]