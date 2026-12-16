import argparse
import csv
import json
from pathlib import Path

from src.cranfield import (
    load_documents,
    load_queries,
    load_relevance
)

from src.index import InvertedIndex

from src.ranking import search_ranked

from src.metrics import evaluate_collection

from src.improvement import search_with_expansion


INDEX_PATH = Path("saved_index/index.json")
RESULTS_PATH = Path("results")


def build_system(use_stemming=True):

    print("\nLoading Cranfield documents...")

    documents = load_documents()

    print("Building inverted index...")

    index = InvertedIndex(
        use_stemming=use_stemming
    )

    index.build_index(documents)

    INDEX_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    index.save(INDEX_PATH)

    print("\nIndex successfully created.")

    print(json.dumps(
        index.index_statistics(),
        indent=4
    ))

    print(f"\nIndex saved to: {INDEX_PATH}")

    return index


def load_system():

    if not INDEX_PATH.exists():

        print("No saved index found. Building a new one.")

        return build_system()

    print("Loading saved index...")

    return InvertedIndex.load(INDEX_PATH)


def display_results(results):

    if not results:

        print("\nNo matching documents found.")

        return

    print("\nSEARCH RESULTS")

    print("-" * 45)

    for rank, result in enumerate(results, start=1):

        print(
            f"{rank}. Document ID: {result['doc_id']} "
            f"| Score: {result['score']:.4f}"
        )


def run_search(index, query, method="bm25", top_k=10):

    results = search_ranked(
        index,
        query,
        method=method,
        top_k=top_k
    )

    display_results(results)

    return results


def evaluate_system(index, queries, relevance, method="bm25"):

    all_results = {}

    print(f"\nEvaluating {len(queries)} queries...")

    for query_id, query in queries.items():

        results = search_ranked(
            index,
            query,
            method=method,
            top_k=100
        )

        ranked_docs = [
            result["doc_id"]
            for result in results
        ]

        all_results[str(query_id)] = ranked_docs

    metrics = evaluate_collection(
        all_results,
        relevance
    )

    return metrics, all_results


def save_evaluation_results(results, filename):

    RESULTS_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = RESULTS_PATH / filename

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Query ID",
            "Ranked Document IDs"
        ])

        for query_id, documents in results.items():

            writer.writerow([
                query_id,
                " ".join(documents)
            ])

    print(f"Results saved to: {output_file}")


def compare_stemming():

    documents = load_documents()

    queries = load_queries()

    relevance = load_relevance()

    print("\nEVALUATION WITH STEMMING")

    stemmed_index = InvertedIndex(
        use_stemming=True
    )

    stemmed_index.build_index(documents)

    stemmed_metrics, stemmed_results = evaluate_system(
        stemmed_index,
        queries,
        relevance
    )

    print("\nEVALUATION WITHOUT STEMMING")

    unstemmed_index = InvertedIndex(
        use_stemming=False
    )

    unstemmed_index.build_index(documents)

    unstemmed_metrics, unstemmed_results = evaluate_system(
        unstemmed_index,
        queries,
        relevance
    )

    print("\nSTEMMING COMPARISON")

    print("-" * 55)

    print(
        f"{'Metric':<15}"
        f"{'With stemming':<20}"
        f"{'Without stemming':<20}"
    )

    for metric in ["P@10", "MAP", "nDCG@10"]:

        print(
            f"{metric:<15}"
            f"{stemmed_metrics[metric]:<20.4f}"
            f"{unstemmed_metrics[metric]:<20.4f}"
        )

    save_evaluation_results(
        stemmed_results,
        "stemmed_results.csv"
    )

    save_evaluation_results(
        unstemmed_results,
        "unstemmed_results.csv"
    )

    return stemmed_metrics, unstemmed_metrics


def evaluate_query_expansion():

    documents = load_documents()

    queries = load_queries()

    relevance = load_relevance()

    index = InvertedIndex(
        use_stemming=True
    )

    index.build_index(documents)

    baseline_results = {}

    expanded_results = {}

    print("\nEvaluating baseline BM25...")

    for query_id, query in queries.items():

        baseline = search_ranked(
            index,
            query,
            method="bm25",
            top_k=100
        )

        baseline_results[str(query_id)] = [
            result["doc_id"]
            for result in baseline
        ]

    print("\nEvaluating query expansion...")

    for query_id, query in queries.items():

        expanded = search_with_expansion(
            index,
            query,
            top_k=100
        )

        expanded_results[str(query_id)] = [
            result["doc_id"]
            for result in expanded["results"]
        ]

    baseline_metrics = evaluate_collection(
        baseline_results,
        relevance
    )

    expanded_metrics = evaluate_collection(
        expanded_results,
        relevance
    )

    print("\nQUERY EXPANSION COMPARISON")

    print("-" * 55)

    print(
        f"{'Metric':<15}"
        f"{'Baseline BM25':<20}"
        f"{'Expanded BM25':<20}"
    )

    for metric in ["P@10", "MAP", "nDCG@10"]:

        print(
            f"{metric:<15}"
            f"{baseline_metrics[metric]:<20.4f}"
            f"{expanded_metrics[metric]:<20.4f}"
        )

    save_evaluation_results(
        baseline_results,
        "baseline_bm25_results.csv"
    )

    save_evaluation_results(
        expanded_results,
        "expanded_bm25_results.csv"
    )

    return baseline_metrics, expanded_metrics


def main():

    parser = argparse.ArgumentParser(
        description="UBaSearch Mini Search Engine"
    )

    subparsers = parser.add_subparsers(
        dest="command"
    )

    # Build command
    subparsers.add_parser("build")

    # Search command
    search_parser = subparsers.add_parser("search")

    search_parser.add_argument(
        "query",
        type=str
    )

    search_parser.add_argument(
        "--method",
        choices=["tfidf", "cosine", "bm25"],
        default="bm25"
    )

    search_parser.add_argument(
        "--top",
        type=int,
        default=10
    )

    # Boolean command
    boolean_parser = subparsers.add_parser("boolean")

    boolean_parser.add_argument(
        "query",
        type=str
    )

    # Phrase command
    phrase_parser = subparsers.add_parser("phrase")

    phrase_parser.add_argument(
        "query",
        type=str
    )

    # Expansion command
    expand_parser = subparsers.add_parser("expand")

    expand_parser.add_argument(
        "query",
        type=str
    )

    # Evaluation commands
    subparsers.add_parser("evaluate")

    subparsers.add_parser("compare-stemming")

    subparsers.add_parser("evaluate-expansion")

    args = parser.parse_args()

    if args.command == "build":

        build_system()

    elif args.command == "search":

        index = load_system()

        run_search(
            index,
            args.query,
            method=args.method,
            top_k=args.top
        )

    elif args.command == "boolean":

        index = load_system()

        results = index.boolean_search(
            args.query
        )

        print("\nBOOLEAN SEARCH RESULTS")

        for doc_id in sorted(
            results,
            key=lambda value: int(value)
        ):

            print(f"Document ID: {doc_id}")

        print(f"\nTotal matching documents: {len(results)}")

    elif args.command == "phrase":

        index = load_system()

        results = index.phrase_search(
            args.query
        )

        print("\nPHRASE SEARCH RESULTS")

        for doc_id in sorted(
            results,
            key=lambda value: int(value)
        ):

            print(f"Document ID: {doc_id}")

        print(f"\nTotal matching documents: {len(results)}")

    elif args.command == "expand":

        index = load_system()

        result = search_with_expansion(
            index,
            args.query
        )

        print("\nOriginal query:")
        print(result["original_query"])

        print("\nExpanded query:")
        print(result["expanded_query"])

        display_results(result["results"])

    elif args.command == "evaluate":

        documents = load_documents()

        queries = load_queries()

        relevance = load_relevance()

        index = InvertedIndex()

        index.build_index(documents)

        metrics, results = evaluate_system(
            index,
            queries,
            relevance
        )

        print("\nBASELINE BM25 EVALUATION")

        for name, value in metrics.items():

            print(f"{name}: {value:.4f}")

        save_evaluation_results(
            results,
            "baseline_evaluation.csv"
        )

    elif args.command == "compare-stemming":

        compare_stemming()

    elif args.command == "evaluate-expansion":

        evaluate_query_expansion()

    else:

        parser.print_help()


if __name__ == "__main__":
    main()