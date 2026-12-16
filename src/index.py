import json
from pathlib import Path
from collections import defaultdict

from src.textproc import preprocess


class InvertedIndex:

    def __init__(self, use_stemming=True):
        self.use_stemming = use_stemming

        # term -> document ID -> list of positions
        self.index = defaultdict(lambda: defaultdict(list))

        # document ID -> processed tokens
        self.documents = {}

        # document ID -> document length
        self.document_lengths = {}

        self.total_documents = 0
        self.vocabulary_size = 0

    def build_index(self, documents):

        self.index = defaultdict(lambda: defaultdict(list))
        self.documents = {}
        self.document_lengths = {}

        for doc_id, document in documents.items():

            # Combine title and abstract for searching.
            text = (
                document.get("title", "")
                + " "
                + document.get("abstract", "")
            )

            tokens = preprocess(
                text,
                use_stemming=self.use_stemming
            )

            self.documents[str(doc_id)] = tokens
            self.document_lengths[str(doc_id)] = len(tokens)

            for position, term in enumerate(tokens):
                self.index[term][str(doc_id)].append(position)

        self.total_documents = len(self.documents)
        self.vocabulary_size = len(self.index)

        return self

    def get_postings(self, term):

        if term not in self.index:
            return {}

        return {
            doc_id: {
                "tf": len(positions),
                "positions": positions
            }
            for doc_id, positions in self.index[term].items()
        }

    def get_document_frequency(self, term):

        return len(self.index.get(term, {}))

    def get_term_frequency(self, term, doc_id):

        doc_id = str(doc_id)

        return len(
            self.index.get(term, {}).get(doc_id, [])
        )

    def save(self, file_path="saved_index/index.json"):

        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "use_stemming": self.use_stemming,
            "index": {
                term: dict(postings)
                for term, postings in self.index.items()
            },
            "documents": self.documents,
            "document_lengths": self.document_lengths,
            "total_documents": self.total_documents,
            "vocabulary_size": self.vocabulary_size
        }

        with file_path.open("w", encoding="utf-8") as file:
            json.dump(data, file)

        return file_path.stat().st_size

    @classmethod
    def load(cls, file_path="saved_index/index.json"):

        file_path = Path(file_path)

        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        instance = cls(
            use_stemming=data["use_stemming"]
        )

        for term, postings in data["index"].items():
            for doc_id, positions in postings.items():
                instance.index[term][doc_id] = positions

        instance.documents = data["documents"]
        instance.document_lengths = data["document_lengths"]
        instance.total_documents = data["total_documents"]
        instance.vocabulary_size = data["vocabulary_size"]

        return instance

    def index_statistics(self):

        return {
            "total_documents": self.total_documents,
            "vocabulary_size": self.vocabulary_size,
            "total_terms": sum(
                self.document_lengths.values()
            ),
            "average_document_length": (
                sum(self.document_lengths.values())
                / self.total_documents
                if self.total_documents else 0
            )
        }