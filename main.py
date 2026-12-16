from src.cranfield import load_documents
from src.index import InvertedIndex


documents = load_documents()

index = InvertedIndex(use_stemming=True)

index.build_index(documents)

index.save()

print("INDEX CREATED SUCCESSFULLY")

print(index.index_statistics())