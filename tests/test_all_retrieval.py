import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingest import get_existing_vector_store, COLLECTION_NAME
from tests.test_expansion_stems import expand_bilingual_query

vs = get_existing_vector_store(collection_name=COLLECTION_NAME)

def dedup_retrieve(vs, query, k=5, fetch_k=12):
    search_q = expand_bilingual_query(query)
    results = vs.similarity_search_with_relevance_scores(search_q, k=fetch_k)
    seen_texts = []
    deduped = []
    
    import re
    for doc, score in results:
        text = doc.page_content.strip()
        norm_key = re.sub(r"\W+", "", text[:120].lower())
        
        is_duplicate = False
        for seen in seen_texts:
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

test_qs = [
    ("ML-1", "കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം?", "01_kerala_income_certificate"),
    ("ML-2", "പുതിയ പാസ്‌പോർട്ടിന് അപേക്ഷിക്കാനുള്ള നടപടിക്രമങ്ങൾ എന്തൊക്കെയാണ്?", "04_indian_passport_guide"),
    ("ML-3", "ലേണേഴ്സ് ലൈസൻസുമായി തനിച്ച് വാഹനം ഓടിക്കാൻ അനുവാദമുണ്ടോ?", "05_driving_licence_guide"),
    ("ML-4", "ഡിജിലോക്കറിലെ ഡ്രൈവിംഗ് ലൈസൻസ് ട്രാഫിക് പോലീസ് സ്വീകരിക്കുമോ?", "06_digilocker_guidance"),
    ("ML-5", "നേറ്റിവിറ്റി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് ജനന സർട്ടിഫിക്കറ്റ് നിർബന്ധമാണോ?", "03_kerala_nativity_certificate"),
    ("EN-1", "What documents are required as proof of income for salaried persons applying for a Kerala Income Certificate?", "01_kerala_income_certificate"),
    ("EN-2", "What must an applicant bring to their Passport Seva Kendra (PSK) appointment?", "04_indian_passport_guide"),
    ("EN-3", "What are the rules regarding driving alone with a Learner's Licence?", "05_driving_licence_guide"),
    ("EN-4", "Under which statutory rule are DigiLocker issued documents legally valid at par with originals?", "06_digilocker_guidance"),
    ("EN-5", "What proof of community can be submitted if an applicant's school record lacks caste mention?", "02_kerala_caste_certificate"),
]

print("=== TESTING RETRIEVAL ACROSS ALL 10 GROUNDED QUESTIONS ===")
for qid, q, exp_doc in test_qs:
    docs = dedup_retrieve(vs, q, k=5, fetch_k=12)
    files = [d.metadata.get("file_name") for d in docs]
    match = any(exp_doc in f for f in files)
    print(f"\n[{qid}] {q[:55]}...")
    print(f"  Target: {exp_doc} -> Match: {match}")
    for i, d in enumerate(docs, 1):
        print(f"    [{i}] score: {d.metadata.get('similarity_score', 0):.4f} | {d.metadata.get('file_name')} | {d.metadata.get('section_title')}")
