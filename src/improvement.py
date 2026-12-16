from collections import Counter

from src.textproc import preprocess
from src.ranking import search_ranked


def expand_query(
    index,
    query,
    feedback_documents=3,
    expansion_terms=5
):

    original_terms = preprocess(
        query,
        use_stemming=index.use_stemming
    )

    initial_results = search_ranked(
        index,
        query,
        method="bm25",
        top_k=feedback_documents
    )

    term_counts = Counter()

    original_term_set = set(original_terms)

    for result in initial_results:

        doc_id = result["doc_id"]

        document_tokens = index.documents[doc_id]

        for term in document_tokens:

            if term not in original_term_set:
                term_counts[term] += 1

    new_terms = [
        term
        for term, count in term_counts.most_common(expansion_terms)
    ]

    expanded_terms = original_terms + new_terms

    expanded_query = " ".join(expanded_terms)

    return expanded_query


def search_with_expansion(
    index,
    query,
    top_k=10
):

    expanded_query = expand_query(index, query)

    results = search_ranked(
        index,
        expanded_query,
        method="bm25",
        top_k=top_k
    )

    return {
        "original_query": query,
        "expanded_query": expanded_query,
        "results": results
    }