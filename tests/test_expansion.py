import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from sentence_transformers import SentenceTransformer
from ingest import load_all_documents, split_documents, DEFAULT_KB_DIR

docs = load_all_documents(DEFAULT_KB_DIR)
chunks = split_documents(docs)

model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
chunk_texts = [c.page_content for c in chunks]
chunk_embs = model.encode(chunk_texts, normalize_embeddings=True)

# Domain dictionary for Malayalam government services
MALAYALAM_TERM_MAP = {
    "വരുമാന": "Income Certificate வருமானம்",
    "ജാതി": "Caste Certificate",
    "നേറ്റിവിറ്റി": "Nativity Certificate Domicile",
    "പാസ്പോർട്ട്": "Indian Passport PSK",
    "പാസ്‌പോർട്ട്": "Indian Passport PSK",
    "ലൈസൻസ്": "Driving Licence Sarathi Learner",
    "ഡിജിലോക്കർ": "DigiLocker IT Rules",
    "രേഖ": "Documents Checklist Proof",
    "നടപടിക്രമം": "Application Procedure Steps",
    "അപേക്ഷ": "Application Portal"
}

def expand_query(q: str) -> str:
    expansions = []
    for k, v in MALAYALAM_TERM_MAP.items():
        if k in q:
            expansions.append(v)
    if expansions:
        return f"{q} ({' '.join(expansions)})"
    return q

questions = [
    "കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം?",
    "പുതിയ പാസ്‌പോർട്ടിന് അപേക്ഷിക്കാനുള്ള നടപടിക്രമങ്ങൾ എന്തൊക്കെയാണ്?",
    "ലേണേഴ്സ് ലൈസൻസുമായി തനിച്ച് വാഹനം ഓടിക്കാൻ അനുവാദമുണ്ടോ?",
    "ഡിജിലോക്കറിലെ ഡ്രൈവിംഗ് ലൈസൻസ് ട്രാഫിക് പോലീസ് സ്വീകരിക്കുമോ?",
    "നേറ്റിവിറ്റി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് ജനന സർട്ടിഫിക്കറ്റ് നിർബന്ധമാണോ?",
    "സർക്കാർ പോർട്ടലിൽ അപ്‌ലോഡ് ചെയ്യുന്ന രേഖകൾ ഏത് ഫോർമാറ്റിലും സൈസിലും ആയിരിക്കണം?",
    "ജാതി സർട്ടിഫിക്കറ്റിന് അപേക്ഷിക്കാൻ എന്തൊക്കെ രേഖകൾ വേണം?"
]

print("=== EXPANDED QUERY RETRIEVAL TEST ===")
for q in questions:
    eq = expand_query(q)
    qv = model.encode(eq, normalize_embeddings=True)
    sims = np.dot(chunk_embs, qv)
    top_indices = np.argsort(sims)[::-1][:3]
    print(f"\nOriginal: {q}")
    print(f"Expanded: {eq}")
    for idx in top_indices:
        fn = chunks[idx].metadata.get("file_name")
        sec = chunks[idx].metadata.get("section_title")
        score = sims[idx]
        print(f"  {score:.4f} | {fn} | {sec}")
