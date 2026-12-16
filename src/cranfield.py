
from pathlib import Path


def parse_cranfield_file(file_path):
    """
    Read a Cranfield-format file and extract its records.

    Returns a dictionary where each key is a record ID
    and each value contains its fields.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    records = {}
    current_id = None
    current_field = None

    with file_path.open(
        "r", encoding="utf-8", errors="replace"
    ) as file:

        for raw_line in file:
            line = raw_line.strip()

            if line.startswith(".I"):
                if current_id is not None:
                    records[current_id] = current_record

                current_id = line[2:].strip()
                current_record = {}
                current_field = None

            elif line.startswith(".") and current_id is not None:
                current_field = line[1:].strip()
                current_record.setdefault(current_field, [])

            elif current_id is not None and current_field is not None:
                current_record[current_field].append(line)

        if current_id is not None:
            records[current_id] = current_record

    return records


def load_documents(file_path="data/cran.all.1400"):
    records = parse_cranfield_file(file_path)

    documents = {}

    for doc_id, fields in records.items():
        documents[doc_id] = {
            "title": " ".join(fields.get("T", [])),
            "authors": " ".join(fields.get("A", [])),
            "bibliography": " ".join(fields.get("B", [])),
            "abstract": " ".join(fields.get("W", []))
        }

    return documents


def load_queries(file_path="data/cran.qry"):
    records = parse_cranfield_file(file_path)

    queries = {}

    for query_id, fields in records.items():
        queries[query_id] = " ".join(
            fields.get("W", [])
        )

    return queries


def load_relevance(file_path="data/cranqrel"):
    relevance = {}

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    with file_path.open(
        "r", encoding="utf-8", errors="replace"
    ) as file:

        for line in file:
            parts = line.split()

            if len(parts) < 3:
                continue

            query_id, doc_id, grade = parts[:3]

            relevance.setdefault(query_id, {})[doc_id] = int(grade)

    return relevance
