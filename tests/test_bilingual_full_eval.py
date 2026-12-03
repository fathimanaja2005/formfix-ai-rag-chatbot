import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import FormFixRAG

rag = FormFixRAG()

test_cases = [
    # 5 Malayalam Questions (Grounded)
    {
        "id": "ML-1",
        "lang": "ml",
        "type": "grounded",
        "q": "കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം?",
        "expected_doc": "01_kerala_income_certificate",
        "expected_facts": ["ആധാർ", "റേഷൻ", "ശമ്പള"]
    },
    {
        "id": "ML-2",
        "lang": "ml",
        "type": "grounded",
        "q": "പുതിയ പാസ്‌പോർട്ടിന് അപേക്ഷിക്കാനുള്ള നടപടിക്രമങ്ങൾ എന്തൊക്കെയാണ്?",
        "expected_doc": "04_indian_passport_guide",
        "expected_facts": ["രജിസ്ട്രേഷൻ", "അപ്പോയിന്റ്മെന്റ്", "വെരിഫിക്കേഷൻ"]
    },
    {
        "id": "ML-3",
        "lang": "ml",
        "type": "grounded",
        "q": "ലേണേഴ്സ് ലൈസൻസുമായി തനിച്ച് വാഹനം ഓടിക്കാൻ അനുവാദമുണ്ടോ?",
        "expected_doc": "05_driving_licence_guide",
        "expected_facts": ["അനുവാദമില്ല", "ഇൻസ്ട്രക്ടർ", "L"]
    },
    {
        "id": "ML-4",
        "lang": "ml",
        "type": "grounded",
        "q": "ഡിജിലോക്കറിലെ ഡ്രൈവിംഗ് ലൈസൻസ് ട്രാഫിക് പോലീസ് സ്വീകരിക്കുമോ?",
        "expected_doc": "06_digilocker_guidance",
        "expected_facts": ["സ്വീകരിക്കും", "നിയമസാധുത"]
    },
    {
        "id": "ML-5",
        "lang": "ml",
        "type": "grounded",
        "q": "നേറ്റിവിറ്റി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് ജനന സർട്ടിഫിക്കറ്റ് നിർബന്ധമാണോ?",
        "expected_doc": "03_kerala_nativity_certificate",
        "expected_facts": ["നിർബന്ധമല്ല", "എസ്.എസ്.എൽ.സി"]
    },
    
    # 5 English Questions (Grounded)
    {
        "id": "EN-1",
        "lang": "en",
        "type": "grounded",
        "q": "What documents are required as proof of income for salaried persons applying for a Kerala Income Certificate?",
        "expected_doc": "01_kerala_income_certificate",
        "expected_facts": ["salary certificate", "form 16"]
    },
    {
        "id": "EN-2",
        "lang": "en",
        "type": "grounded",
        "q": "What must an applicant bring to their Passport Seva Kendra (PSK) appointment?",
        "expected_doc": "04_indian_passport_guide",
        "expected_facts": ["original", "photocopies"]
    },
    {
        "id": "EN-3",
        "lang": "en",
        "type": "grounded",
        "q": "What are the rules regarding driving alone with a Learner's Licence?",
        "expected_doc": "05_driving_licence_guide",
        "expected_facts": ["accompanied", "instructor", "l"]
    },
    {
        "id": "EN-4",
        "lang": "en",
        "type": "grounded",
        "q": "Under which statutory rule are DigiLocker issued documents legally valid at par with originals?",
        "expected_doc": "06_digilocker_guidance",
        "expected_facts": ["rule 9a", "information technology"]
    },
    {
        "id": "EN-5",
        "lang": "en",
        "type": "grounded",
        "q": "What proof of community can be submitted if an applicant's school record lacks caste mention?",
        "expected_doc": "02_kerala_caste_certificate",
        "expected_facts": ["parents", "village officer"]
    },

    # Unsupported Questions (Out-of-Domain)
    {
        "id": "ML-U1",
        "lang": "ml",
        "type": "unsupported",
        "q": "ജപ്പാൻ ടൂറിസ്റ്റ് വിസയ്ക്ക് എങ്ങനെ അപേക്ഷിക്കാം?",
        "expected_doc": None,
        "expected_facts": ["കണ്ടെത്താനായില്ല"]
    },
    {
        "id": "EN-U1",
        "lang": "en",
        "type": "unsupported",
        "q": "How can I apply for a tourist visa to visit Japan from India?",
        "expected_doc": None,
        "expected_facts": ["not available in the uploaded"]
    }
]

print("=== STARTING BILINGUAL FULL EVALUATION ===")
results = []
for tc in test_cases:
    print(f"\n[{tc['id']}] Running ({tc['lang'].upper()} - {tc['type']}): {tc['q']}")
    res = rag.ask(tc["q"], k=5, user_lang=tc["lang"])
    ans = res["answer"]
    sources = res["sources"]
    
    # Check retrieved docs
    retrieved_fns = [s["file_name"] for s in sources]
    doc_match = (tc["expected_doc"] is None) or any(tc["expected_doc"] in fn for fn in retrieved_fns)
    
    # Check language of answer
    import re
    has_ml_chars = bool(re.search(r"[\u0D00-\u0D7F]", ans))
    correct_lang = has_ml_chars if tc["lang"] == "ml" else (not has_ml_chars)
    
    # Check inline citations for grounded queries
    citations = re.findall(r"\[(\d+)\]", ans)
    citations_ok = len(citations) > 0 if tc["type"] == "grounded" else len(citations) == 0
    
    print(f"  Retrieved files: {retrieved_fns}")
    print(f"  Doc match: {doc_match} | Correct language: {correct_lang} | Citations: {citations}")
    print(f"  Answer preview:\n{ans[:200]}...\n")
    
    results.append({
        "id": tc["id"],
        "doc_match": doc_match,
        "correct_lang": correct_lang,
        "citations_ok": citations_ok,
        "answer": ans
    })

print("\n=== EVALUATION SUMMARY ===")
for r in results:
    status = "PASS" if (r["doc_match"] and r["correct_lang"] and r["citations_ok"]) else "CHECK"
    print(f"  {r['id']}: {status} (Doc: {r['doc_match']}, Lang: {r['correct_lang']}, Citations: {r['citations_ok']})")
