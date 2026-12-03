import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingest import get_existing_vector_store, COLLECTION_NAME

vs = get_existing_vector_store(collection_name=COLLECTION_NAME)

def dedup_retrieve(vs, query, k=5, fetch_k=12):
    results = vs.similarity_search_with_relevance_scores(query, k=fetch_k)
    seen_texts = []
    deduped = []
    
    for doc, score in results:
        text = doc.page_content.strip()
        # Normalization for similarity check: first 80 alphanumeric chars
        import re
        norm_key = re.sub(r"\W+", "", text[:120].lower())
        
        is_duplicate = False
        for seen in seen_texts:
            # If start is identical or heavy substring match
            if norm_key[:60] in seen or seen[:60] in norm_key:
                is_duplicate = True
                break
        
        if not is_duplicate:
            seen_texts.append(norm_key)
            doc.metadata["similarity_score"] = float(score)
            deduped.append(doc)
            if len(deduped) >= k:
                break
                
    return deduped

print("--- Testing EN-3 (Driving Alone) ---")
q_en = "What are the rules regarding driving alone with a Learner's Licence?"
docs_en = dedup_retrieve(vs, q_en, k=5, fetch_k=12)
for i, d in enumerate(docs_en, 1):
    print(f"[{i}] {d.metadata.get('file_name')} | {d.metadata.get('section_title')} | score: {d.metadata.get('similarity_score', 0):.4f}")
    print(f"    Excerpt: {d.page_content[:100].replace(chr(10), ' ')}")

print("\n--- Testing ML-3 (Driving Alone Malayalam) ---")
q_ml = "ലേണേഴ്സ് ലൈസൻസുമായി തനിച്ച് വാഹനം ഓടിക്കാൻ അനുവാദമുണ്ടോ? (Learner Licence rules driving alone instructor accompanied)"
docs_ml = dedup_retrieve(vs, q_ml, k=5, fetch_k=12)
for i, d in enumerate(docs_ml, 1):
    print(f"[{i}] {d.metadata.get('file_name')} | {d.metadata.get('section_title')} | score: {d.metadata.get('similarity_score', 0):.4f}")
    print(f"    Excerpt: {d.page_content[:100].replace(chr(10), ' ')}")
