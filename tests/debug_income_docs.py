import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingest import get_existing_vector_store, COLLECTION_NAME

vs = get_existing_vector_store(collection_name=COLLECTION_NAME)
q = "കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം? (Kerala Income Certificate documents required checklist proof certificates)"
results = vs.similarity_search_with_relevance_scores(q, k=8)
print(f"Query: {q}\n")
for i, (d, score) in enumerate(results):
    fn = d.metadata.get("file_name")
    sec = d.metadata.get("section_title")
    print(f"{i+1}. score={score:.4f} | {fn} | {sec}")
    print(f"   excerpt: {d.page_content[:140].replace(chr(10), ' ')}")
