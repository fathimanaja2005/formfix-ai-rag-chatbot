import re

MALAYALAM_DOMAIN_STEMS = {
    "പാസ്പോ": "Indian Passport PSK Application appointment Police verification steps procedure documents",
    "പാസ്‌പോ": "Indian Passport PSK Application appointment Police verification steps procedure documents",
    "വരുമാന": "Kerala Income Certificate revenue office Varumana salary documents checklist proof identity",
    "ജാതി": "Kerala Caste Certificate community revenue officer proof school record SSLC",
    "നേറ്റിവിറ്റി": "Kerala Nativity Certificate domicile birth certificate SSLC mandatory",
    "ലൈസൻ": "Driving Licence Sarathi learner test Parivahan",
    "ഡ്രൈവിംഗ്": "Driving Licence Sarathi learner test Parivahan",
    "ലേണേഴ്": "Learner Licence rules driving alone instructor accompanied vehicle",
    "തനിച്ച്": "drive alone accompanied instructor permanent licence holder L plate rules",
    "ഡിജിലോക്ക": "DigiLocker IT Rules digital driving licence traffic police accepted validity documents Rule 9A",
    "സ്വീകരി": "traffic police accepted legally valid original physical documents Rule 9A",
    "ജനന": "birth certificate SSLC mandatory required alternative",
    "നിർബന്ധ": "mandatory compulsory required alternative proof",
    "രേഖ": "documents required checklist proof identity",
    "ഫോർമാറ്റ": "file format size digital upload PDF JPEG photo standards 100 KB 500 KB",
    "ഫോർമാറ്റ്": "file format size digital upload PDF JPEG photo standards 100 KB 500 KB",
    "സൈസ": "file format size upload 100 KB 500 KB PDF",
    "സൈസ്": "file format size upload 100 KB 500 KB PDF",
    "റേഷൻ": "Ration Card address proof residence",
    "ആധാർ": "Aadhaar Card identity proof",
}

def is_malayalam_text(text: str) -> bool:
    return bool(re.search(r"[\u0D00-\u0D7F]", text))

def normalize_malayalam_text(text: str) -> str:
    return text.replace("\u200c", "").replace("\u200d", "").strip()

def expand_bilingual_query(query: str) -> str:
    if not is_malayalam_text(query):
        return query

    norm = normalize_malayalam_text(query)
    anchor_terms = []
    for stem, eng in MALAYALAM_DOMAIN_STEMS.items():
        base_stem = stem.rstrip("\u0D4D")
        if stem in norm or (len(base_stem) >= 3 and base_stem in norm):
            anchor_terms.append(eng)

    if anchor_terms:
        unique_tokens = list(dict.fromkeys(" ".join(anchor_terms).split()))
        return f"{query} ({' '.join(unique_tokens)})"
    return query

qs = [
    "കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം?",
    "പുതിയ പാസ്‌പോർട്ടിന് അപേക്ഷിക്കാനുള്ള നടപടിക്രമങ്ങൾ എന്തൊക്കെയാണ്?",
    "ലേണേഴ്സ് ലൈസൻസുമായി തനിച്ച് വാഹനം ഓടിക്കാൻ അനുവാദമുണ്ടോ?",
    "ഡിജിലോക്കറിലെ ഡ്രൈവിംഗ് ലൈസൻസ് ട്രാഫിക് പോലീസ് സ്വീകരിക്കുമോ?",
    "നേറ്റിവിറ്റി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് ജനന സർട്ടിഫിക്കറ്റ് നിർബന്ധമാണോ?",
]

for q in qs:
    print(f"Q: {q}")
    print(f"Expanded: {expand_bilingual_query(q)}\n")
