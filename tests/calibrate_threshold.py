import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from sentence_transformers import SentenceTransformer
from ingest import load_all_documents, split_documents, DEFAULT_KB_DIR

docs = load_all_documents(DEFAULT_KB_DIR)
# Filter out the unrelated file if needed, or see all
chunks = split_documents(docs)

model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# Precompute chunk embeddings
print(f"Embedding {len(chunks)} chunks...")
chunk_texts = [c.page_content for c in chunks]
chunk_embs = model.encode(chunk_texts, normalize_embeddings=True)

test_queries = [
    # Grounded Malayalam
    ("ML-G1", "ml", "grounded", "കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം?", "01_kerala_income_certificate"),
    ("ML-G2", "ml", "grounded", "പുതിയ പാസ്‌പോർട്ടിന് അപേക്ഷിക്കാനുള്ള നടപടിക്രമങ്ങൾ എന്തൊക്കെയാണ്?", "04_indian_passport_guide"),
    ("ML-G3", "ml", "grounded", "ലേണേഴ്സ് ലൈസൻസുമായി തനിച്ച് വാഹനം ഓടിക്കാൻ അനുവാദമുണ്ടോ?", "05_driving_licence_guide"),
    ("ML-G4", "ml", "grounded", "ഡിജിലോക്കറിലെ ഡ്രൈവിംഗ് ലൈസൻസ് ട്രാഫിക് പോലീസ് സ്വീകരിക്കുമോ?", "06_digilocker_guidance"),
    ("ML-G5", "ml", "grounded", "നേറ്റിവിറ്റി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് ജനന സർട്ടിഫിക്കറ്റ് നിർബന്ധമാണോ?", "03_kerala_nativity_certificate"),
    ("ML-G6", "ml", "grounded", "ജാതി സർട്ടിഫിക്കറ്റിന് അപേക്ഷിക്കാൻ എന്തൊക്കെ രേഖകൾ വേണം?", "02_kerala_caste_certificate"),
    ("ML-G7", "ml", "grounded", "സർക്കാർ പോർട്ടലിൽ അപ്‌ലോഡ് ചെയ്യുന്ന രേഖകൾ ഏത് ഫോർമാറ്റിലും സൈസിലും ആയിരിക്കണം?", "07_government_application_faqs"),
    
    # Grounded English
    ("EN-G1", "en", "grounded", "What documents are required for Kerala Income Certificate?", "01_kerala_income_certificate"),
    ("EN-G2", "en", "grounded", "What are the rules regarding driving alone with a Learner's Licence?", "05_driving_licence_guide"),
    ("EN-G3", "en", "grounded", "What must an applicant bring to their Passport Seva Kendra (PSK) appointment?", "04_indian_passport_guide"),
    ("EN-G4", "en", "grounded", "Under which statutory rule are DigiLocker issued documents legally valid?", "06_digilocker_guidance"),
    ("EN-G5", "en", "grounded", "What proof of community can be submitted if school record lacks caste mention?", "02_kerala_caste_certificate"),
    
    # Out-of-Domain Malayalam (Unsupported)
    ("ML-U1", "ml", "unsupported", "ജപ്പാൻ ടൂറിസ്റ്റ് വിസയ്ക്ക് എങ്ങനെ അപേക്ഷിക്കാം?", None),
    ("ML-U2", "ml", "unsupported", "യുഎസ് എച്ച്1ബി വിസ അപേക്ഷാ ഫീസ് എത്രയാണ്?", None),
    ("ML-U3", "ml", "unsupported", "ഇന്ത്യൻ ഓഹരി വിപണിയിൽ എങ്ങനെ നിക്ഷേപം തുടങ്ങാം?", None),
    ("ML-U4", "ml", "unsupported", "നാളെ കൊച്ചിയിലെ കാലാവസ്ഥ എങ്ങനെയായിരിക്കും?", None),
    
    # Out-of-Domain English (Unsupported)
    ("EN-U1", "en", "unsupported", "How can I apply for a tourist visa to visit Japan from India?", None),
    ("EN-U2", "en", "unsupported", "What are the income tax slab rates for financial year 2024-25?", None),
    ("EN-U3", "en", "unsupported", "How to bake a chocolate cake at home?", None)
]

print("\n=== THRESHOLD CALIBRATION ANALYSIS ===")
grounded_max_scores = []
unsupported_max_scores = []

for qid, lang, qtype, qtext, expected_doc in test_queries:
    qv = model.encode(qtext, normalize_embeddings=True)
    sims = np.dot(chunk_embs, qv)
    top_indices = np.argsort(sims)[::-1][:5]
    top_score = sims[top_indices[0]]
    
    top_chunks_info = []
    expected_doc_found = False
    for idx in top_indices:
        fn = chunks[idx].metadata.get("file_name", "")
        sec = chunks[idx].metadata.get("section_title", "")
        score = sims[idx]
        if expected_doc and expected_doc in fn:
            expected_doc_found = True
        top_chunks_info.append(f"{fn} ({score:.4f})")
        
    if qtype == "grounded":
        grounded_max_scores.append(top_score)
        match_str = "MATCH" if expected_doc_found else "MISS"
        print(f"[{qid} {lang.upper()}] Top: {top_score:.4f} | {match_str} | Top 3: {', '.join(top_chunks_info[:3])}")
    else:
        unsupported_max_scores.append(top_score)
        print(f"[{qid} {lang.upper()} UNSUPPORTED] Top: {top_score:.4f} | Top 3: {', '.join(top_chunks_info[:3])}")

print("\n--- SUMMARY OF SIMILARITY DISTRIBUTIONS ---")
print(f"Grounded Queries (N={len(grounded_max_scores)}):")
print(f"  Min Top-1: {min(grounded_max_scores):.4f}")
print(f"  Mean Top-1: {np.mean(grounded_max_scores):.4f}")
print(f"  Max Top-1: {max(grounded_max_scores):.4f}")

print(f"\nUnsupported Queries (N={len(unsupported_max_scores)}):")
print(f"  Min Top-1: {min(unsupported_max_scores):.4f}")
print(f"  Mean Top-1: {np.mean(unsupported_max_scores):.4f}")
print(f"  Max Top-1: {max(unsupported_max_scores):.4f}")
