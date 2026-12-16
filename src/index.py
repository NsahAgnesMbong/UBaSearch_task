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

    def phrase_search(self, phrase):

        tokens = preprocess(
            phrase,
            use_stemming=self.use_stemming
        )

        if not tokens:
            return set()

        first_term = tokens[0]

        candidate_docs = set(
            self.index.get(first_term, {}).keys()
        )

        results = set()

        for doc_id in candidate_docs:

            first_positions = self.index[first_term][doc_id]

            for start_position in first_positions:

                phrase_found = True

                for offset, term in enumerate(tokens[1:], start=1):

                    expected_position = start_position + offset

                    positions = self.index.get(term, {}).get(doc_id, [])

                    if expected_position not in positions:
                        phrase_found = False
                        break

                if phrase_found:
                    results.add(doc_id)
                    break

        return results

    def boolean_search(self, query):

        import re

        pattern = r'"[^"]+"|AND|OR|NOT|\(|\)|[^\s()]+'

        tokens = re.findall(pattern, query, flags=re.IGNORECASE)

        if not tokens:
            return set()

        tokens = [
            token if token in ("(", ")")
            else token.upper() if token.upper() in ("AND", "OR", "NOT")
            else token
            for token in tokens
        ]

        universe = set(self.documents.keys())

        position = 0

        def parse_or():

            nonlocal position

            result = parse_and()

            while position < len(tokens) and tokens[position] == "OR":

                position += 1

                right = parse_and()

                result = result | right

            return result

        def parse_and():

            nonlocal position

            result = parse_unary()

            while position < len(tokens) and tokens[position] == "AND":

                position += 1

                right = parse_unary()

                result = result & right

            return result

        def parse_unary():

            nonlocal position

            if position < len(tokens) and tokens[position] == "NOT":

                position += 1

                return universe - parse_unary()

            if position < len(tokens) and tokens[position] == "(":

                position += 1

                result = parse_or()

                if position >= len(tokens) or tokens[position] != ")":
                    raise ValueError("Missing closing parenthesis")

                position += 1

                return result

            if position >= len(tokens):
                raise ValueError("Incomplete Boolean expression")

            token = tokens[position]

            position += 1

            if token.startswith('"') and token.endswith('"'):

                return self.phrase_search(token[1:-1])

            processed = preprocess(
                token,
                use_stemming=self.use_stemming
            )

            if not processed:
                return set()

            result = set()

            for term in processed:
                result |= set(self.index.get(term, {}).keys())

            return result

        result = parse_or()

        if position != len(tokens):
            raise ValueError("Invalid Boolean expression")

        return result