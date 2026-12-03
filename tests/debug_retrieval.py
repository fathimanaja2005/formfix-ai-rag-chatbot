import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingest import get_existing_vector_store, COLLECTION_NAME

vs = get_existing_vector_store(collection_name=COLLECTION_NAME)
results = vs.similarity_search_with_relevance_scores("Learner Licence drive alone accompanied instructor", k=10)
for i, (d, score) in enumerate(results):
    fn = d.metadata.get("file_name")
    sec = d.metadata.get("section_title")
    print(f"{i+1}. score={score:.4f} | {fn} | {sec}")
    print(f"   excerpt: {d.page_content[:150].replace(chr(10), ' ')}")
