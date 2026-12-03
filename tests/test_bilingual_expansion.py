import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sentence_transformers import SentenceTransformer
import numpy as np
from ingest import load_all_documents, split_documents, DEFAULT_KB_DIR

docs = load_all_documents(DEFAULT_KB_DIR)
chunks = split_documents(docs)

model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
chunk_texts = [c.page_content for c in chunks]
chunk_embs = model.encode(chunk_texts, normalize_embeddings=True)

MALAYALAM_STEM_MAP = {
    'പാസ്പോർട്ട': 'Indian Passport PSK Application appointment Police verification',
    'പാസ്പോർട്ട്': 'Indian Passport PSK Application appointment Police verification',
    'വരുമാന': 'Kerala Income Certificate revenue office Varumana',
    'ജാതി': 'Kerala Caste Certificate community revenue officer',
    'നേറ്റിവിറ്റി': 'Kerala Nativity Certificate domicile birth certificate SSLC',
    'ലൈസൻസ്': 'Driving Licence Sarathi learner test Parivahan',
    'ഡ്രൈവിംഗ്': 'Driving Licence Sarathi learner test Parivahan',
    'ലേണേഴ്സ്': 'Learner Licence rules driving alone instructor',
    'ഡിജിലോക്കർ': 'DigiLocker IT Rules digital documents legal validity',
    'ഫോർമാറ്റ്': 'file format size digital upload PDF JPEG photo standards',
    'സൈസ്': 'file format size upload 100 KB 500 KB PDF',
}

def normalize_ml(text: str) -> str:
    return text.replace('\u200c', '').replace('\u200d', '')

def expand_bilingual_query(q: str) -> str:
    nq = normalize_ml(q)
    terms = []
    for stem, eng in MALAYALAM_STEM_MAP.items():
        if stem in nq:
            terms.append(eng)
    if terms:
        joined_terms = " ".join(terms)
        return f"{q} ({joined_terms})"
    return q

questions = [
    ("Q1", "കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം?", "01_kerala_income_certificate"),
    ("Q2", "പുതിയ പാസ്‌പോർട്ടിന് അപേക്ഷിക്കാനുള്ള നടപടിക്രമങ്ങൾ എന്തൊക്കെയാണ്?", "04_indian_passport_guide"),
    ("Q3", "ലേണേഴ്സ് ലൈസൻസുമായി തനിച്ച് വാഹനം ഓടിക്കാൻ അനുവാദമുണ്ടോ?", "05_driving_licence_guide"),
    ("Q4", "ഡിജിലോക്കറിലെ ഡ്രൈവിംഗ് ലൈസൻസ് ട്രാഫിക് പോലീസ് സ്വീകരിക്കുമോ?", "06_digilocker_guidance"),
    ("Q5", "നേറ്റിവിറ്റി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് ജനന സർട്ടിഫിക്കറ്റ് നിർബന്ധമാണോ?", "03_kerala_nativity_certificate"),
    ("Q6", "സർക്കാർ പോർട്ടലിൽ അപ്‌ലോഡ് ചെയ്യുന്ന രേഖകൾ ഏത് ഫോർമാറ്റിലും സൈസിലും ആയിരിക്കണം?", "07_government_application_faqs"),
    ("Q7", "ജാതി സർട്ടിഫിക്കറ്റിന് അപേക്ഷിക്കാൻ എന്തൊക്കെ രേഖകൾ വേണം?", "02_kerala_caste_certificate")
]

print("=== BILINGUAL EXPANSION RETRIEVAL TEST ===")
for qid, q, expected in questions:
    eq = expand_bilingual_query(q)
    qv = model.encode(eq, normalize_embeddings=True)
    sims = np.dot(chunk_embs, qv)
    top_indices = np.argsort(sims)[::-1][:3]
    print(f"\n{qid}: {q}")
    for idx in top_indices:
        fn = chunks[idx].metadata.get('file_name')
        sec = chunks[idx].metadata.get('section_title')
        score = sims[idx]
        match = "MATCH" if expected in fn else "OTHER"
        print(f"  {score:.4f} | [{match}] {fn} | {sec}")
