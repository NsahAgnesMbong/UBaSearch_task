from src.index import InvertedIndex


def sample_documents():

    return {
        "1": {
            "title": "Computer networks",
            "abstract": "Computer networks connect systems."
        },
        "2": {
            "title": "Computer systems",
            "abstract": "Systems use networks."
        }
    }


def test_build_index():

    index = InvertedIndex()
    index.build_index(sample_documents())

    assert index.total_documents == 2
    assert index.vocabulary_size > 0


def test_term_frequency():

    index = InvertedIndex()
    index.build_index(sample_documents())

    assert index.get_term_frequency("network", "1") > 0


def test_document_frequency():

    index = InvertedIndex()
    index.build_index(sample_documents())

    assert index.get_document_frequency("network") > 0


def test_save_and_load(tmp_path):

    index = InvertedIndex()
    index.build_index(sample_documents())

    file_path = tmp_path / "test_index.json"

    index.save(file_path)

    loaded_index = InvertedIndex.load(file_path)

    assert loaded_index.total_documents == 2
    assert loaded_index.vocabulary_size == index.vocabulary_size