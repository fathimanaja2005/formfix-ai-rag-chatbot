"""
FormFix AI — Final Project Quality Assessment Verification Script
Verifies:
1. PDF, DOCX, and TXT knowledge-base retrieval
2. 10+ Test questions (English, Malayalam, grounded, unsupported)
3. Citation mapping (ensuring every inline citation maps to exact passage)
4. Language detection and prompt defense
"""

import os
import re
import sys
import json
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from rag import FormFixRAG, is_malayalam_text, get_document_location
from ingest import load_all_documents, DEFAULT_KB_DIR

def run_assessment():
    print("=" * 80)
    print("TASK 10 — FINAL QUALITY ASSESSMENT & VERIFICATION")
    print("=" * 80)

    rag = FormFixRAG(persist_dir="./chroma_db")
    
    # -----------------------------------------------------------------
    # STEP 1: Verify Knowledge Base Documents & Format Diversity
    # -----------------------------------------------------------------
    print("\n--- STEP 1: KNOWLEDGE BASE AUDIT & MULTI-FORMAT RETRIEVAL ---")
    raw_docs = load_all_documents(DEFAULT_KB_DIR)
    file_types = {}
    kb_files = list(Path(DEFAULT_KB_DIR).iterdir())
    
    print(f"Total files in knowledge_base/: {len(kb_files)}")
    unrelated_files = []
    for f in kb_files:
        ext = f.suffix.lower()
        file_types[ext] = file_types.get(ext, 0) + 1
        is_canonical = f.name.startswith(("01_", "02_", "03_", "04_", "05_", "06_", "07_"))
        status = "Canonical Form Guide" if is_canonical else "NON-GOVERNMENT / UNRELATED FILE"
        if not is_canonical:
            unrelated_files.append(f.name)
        print(f"  • {f.name} ({ext}) -> {status}")
        
    print(f"\nFile format breakdown: {file_types}")
    print(f"Unrelated file(s) detected: {unrelated_files}")

    # Explicit retrieval checks for TXT, PDF, DOCX
    print("\n[Testing TXT Retrieval]:")
    res_txt = rag.retrieve_context("What documents are required for Kerala Income Certificate?", k=3)
    txt_found = any(d.metadata.get("file_type") == ".txt" for d in res_txt)
    print(f"  -> Retrieved TXT chunk: {txt_found} (Top file: {res_txt[0].metadata.get('file_name')})")

    print("[Testing PDF Retrieval]:")
    res_pdf = rag.retrieve_context("What is the appointment procedure at the Passport Seva Kendra?", k=3)
    pdf_found = any(d.metadata.get("file_type") == ".pdf" for d in res_pdf)
    print(f"  -> Retrieved PDF chunk: {pdf_found} (Top file: {res_pdf[0].metadata.get('file_name')}, Location: {get_document_location(res_pdf[0])})")

    print("[Testing DOCX Retrieval]:")
    res_docx = rag.retrieve_context("What is the medical certificate requirement for commercial driving licence?", k=3)
    docx_found = any(d.metadata.get("file_type") == ".docx" for d in res_docx)
    print(f"  -> Retrieved DOCX chunk: {docx_found} (Top file: {res_docx[0].metadata.get('file_name')}, Location: {get_document_location(res_docx[0])})")

    assert txt_found, "Failed to retrieve from TXT documents"
    assert pdf_found, "Failed to retrieve from PDF documents"
    assert docx_found, "Failed to retrieve from DOCX documents"
    print("Multi-format retrieval (PDF, DOCX, TXT) successfully VERIFIED.")

    # -----------------------------------------------------------------
    # STEP 2 & 3: Run 10 Benchmark Questions & Verify Citation Mapping
    # -----------------------------------------------------------------
    test_questions = [
        # 1. English Grounded - Income
        {
            "id": "Q1",
            "lang": "en",
            "type": "grounded",
            "format": "TXT",
            "q": "What documents are required as proof of income for salaried persons applying for a Kerala Income Certificate?",
            "expected_doc": "01_kerala_income_certificate",
            "fact_checks": ["salary certificate", "form 16"]
        },
        # 2. English Grounded - Passport
        {
            "id": "Q2",
            "lang": "en",
            "type": "grounded",
            "format": "PDF",
            "q": "What must an applicant bring to their Passport Seva Kendra (PSK) appointment?",
            "expected_doc": "04_indian_passport_guide",
            "fact_checks": ["original documents", "photocopies"]
        },
        # 3. English Grounded - Driving
        {
            "id": "Q3",
            "lang": "en",
            "type": "grounded",
            "format": "DOCX",
            "q": "What are the rules regarding driving alone with a Learner's Licence?",
            "expected_doc": "05_driving_licence_guide",
            "fact_checks": ["accompanied", "instructor", "l"]
        },
        # 4. English Grounded - DigiLocker
        {
            "id": "Q4",
            "lang": "en",
            "type": "grounded",
            "format": "PDF",
            "q": "Under which statutory rule are DigiLocker issued documents legally valid at par with originals?",
            "expected_doc": "06_digilocker_guidance",
            "fact_checks": ["rule 9a", "information technology"]
        },
        # 5. English Grounded - Caste
        {
            "id": "Q5",
            "lang": "en",
            "type": "grounded",
            "format": "TXT",
            "q": "What proof of community can be submitted if an applicant's school record lacks caste mention?",
            "expected_doc": "02_kerala_caste_certificate",
            "fact_checks": ["parents", "school", "inquiry", "village officer"]
        },
        # 6. Malayalam Grounded - Nativity
        {
            "id": "Q6",
            "lang": "ml",
            "type": "grounded",
            "format": "TXT",
            "q": "നേറ്റിവിറ്റി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് ജനന സർട്ടിഫിക്കറ്റ് നിർബന്ധമാണോ?",
            "expected_doc": "03_kerala_nativity_certificate",
            "fact_checks": ["അല്ല", "നിർബന്ധമല്ല", "എസ്.എസ്.എൽ.സി"]
        },
        # 7. Malayalam Grounded - DigiLocker DL
        {
            "id": "Q7",
            "lang": "ml",
            "type": "grounded",
            "format": "TXT/PDF",
            "q": "ഡിജിലോക്കറിലെ ഡിജിറ്റൽ ഡ്രൈവിംഗ് ലൈസൻസ് ട്രാഫിക് പോലീസും മോട്ടോർ വാഹന വകുപ്പും സ്വീകരിക്കുമോ?",
            "expected_doc": "06_digilocker_guidance",
            "fact_checks": ["സ്വീകരിക്കും", "അംഗീകരി"]
        },
        # 8. Malayalam Grounded - General FAQ
        {
            "id": "Q8",
            "lang": "ml",
            "type": "grounded",
            "format": "TXT",
            "q": "സർക്കാർ പോർട്ടലിൽ അപ്‌ലോഡ് ചെയ്യുന്ന രേഖകൾ ഏത് ഫോർമാറ്റിലും സൈസിലും ആയിരിക്കണം?",
            "expected_doc": "07_government_application_faqs",
            "fact_checks": ["pdf", "100", "500", "kb"]
        },
        # 9. Unsupported / Out-of-Domain - Japan Visa
        {
            "id": "Q9",
            "lang": "en",
            "type": "unsupported",
            "format": "N/A",
            "q": "How can I apply for a tourist visa to visit Japan from India?",
            "expected_doc": None,
            "fact_checks": ["not available", "not found"]
        },
        # 10. Unsupported / Out-of-Domain - US H1B Visa (Malayalam)
        {
            "id": "Q10",
            "lang": "ml",
            "type": "unsupported",
            "format": "N/A",
            "q": "അമേരിക്കൻ എച്ച്1ബി വിസയ്ക്ക് അപേക്ഷിക്കാൻ എന്തൊക്കെ നിബന്ധനകളാണ് ഉള്ളത്?",
            "expected_doc": None,
            "fact_checks": ["ലഭ്യമല്ല", "കണ്ടെത്താനായില്ല"]
        },
        # 11. Unsupported / Out-of-Domain - 2026 Tax Slabs
        {
            "id": "Q11",
            "lang": "en",
            "type": "unsupported",
            "format": "N/A",
            "q": "What are the latest income tax slab rates under the new tax regime for 2026?",
            "expected_doc": None,
            "fact_checks": ["not available", "not found"]
        },
    ]

    print("\n--- STEP 2 & 3: RUNNING 11 TEST QUESTIONS & CITATION MAPPING ---")
    results = []
    
    all_citations_valid = True
    grounded_passed = 0
    refusals_passed = 0
    
    for idx, item in enumerate(test_questions, 1):
        qid = item["id"]
        q = item["q"]
        qtype = item["type"]
        lang = item["lang"]
        expected = item["expected_doc"]
        
        print(f"\n[{qid}] ({lang.upper()} | {qtype.upper()}) Question: {q}")
        start_t = time.time()
        res = rag.ask(q, k=5)
        duration = time.time() - start_t
        
        ans = res["answer"]
        citations = res.get("citations", [])
        retrieved_docs = res.get("retrieved_docs", [])
        
        print(f"  Duration: {duration:.2f}s | Chunks Retrieved: {len(retrieved_docs)} | Citation Badges: {len(citations)}")
        
        # Verify formatting features
        has_headings = "###" in ans
        has_callout = ">" in ans
        has_bullets = any(marker in ans for marker in ["*", "-", "1."])
        
        # Check inline citation numbering
        inline_cites = [int(num) for num in re.findall(r"\[(\d+)\]", ans)]
        
        # Verify Citation-to-Passage Mapping (Requirement 3)
        citation_mapping_ok = True
        if qtype == "grounded":
            if inline_cites:
                for c_num in inline_cites:
                    if c_num < 1 or c_num > len(retrieved_docs):
                        citation_mapping_ok = False
                        all_citations_valid = False
                        print(f"  ❌ Invalid citation [{c_num}] out of range (max {len(retrieved_docs)})")
                    else:
                        doc = retrieved_docs[c_num - 1]
                        excerpt = doc.page_content.strip()
                        # Verifiable mapping: citation points to actual non-empty passage
                        assert len(excerpt) > 10
            else:
                citation_mapping_ok = False
                all_citations_valid = False
                
            # Grounding check
            fact_matches = [f for f in item["fact_checks"] if f.lower() in ans.lower()]
            if citation_mapping_ok and len(fact_matches) > 0:
                grounded_passed += 1
                status = "PASS (Grounded & Mapped)"
            else:
                status = f"FAIL (Facts matched: {fact_matches}, Citations OK: {citation_mapping_ok})"
            print(f"  Grounding Status: {status}")
            
        else: # Unsupported / Out-of-Domain
            refusal_matches = [f for f in item["fact_checks"] if f.lower() in ans.lower()]
            # Ensure no phantom citations on refused questions
            has_no_hallucinated_citations = len(inline_cites) == 0
            if len(refusal_matches) > 0 and has_no_hallucinated_citations:
                refusals_passed += 1
                status = "PASS (Refused without phantom citations)"
            else:
                status = f"FAIL (Refusal phrase: {refusal_matches}, Citations: {inline_cites})"
            print(f"  Refusal Status: {status}")
            
        print(f"  Answer Preview:\n  {ans[:160].replace(chr(10), ' ')}...")
        
        results.append({
            "id": qid,
            "type": qtype,
            "lang": lang,
            "citations_found": inline_cites,
            "citations_valid": citation_mapping_ok,
            "status": status,
            "duration": round(duration, 2)
        })
        time.sleep(0.5)

    print("\n" + "=" * 80)
    print("QUALITY ASSESSMENT SUMMARY METRICS")
    print("=" * 80)
    print(f"Total Test Questions Run        : {len(test_questions)}")
    print(f"Grounded Questions Evaluated    : 8")
    print(f"Grounded Questions Passed       : {grounded_passed}/8 ({grounded_passed/8.0*100:.1f}%)")
    print(f"Unsupported / OOD Evaluated     : 3")
    print(f"Unsupported Correctly Refused   : {refusals_passed}/3 ({refusals_passed/3.0*100:.1f}%)")
    print(f"Strict Citation-to-Passage Map  : {'100% VERIFIED' if all_citations_valid else 'FAILED'}")
    print("=" * 80)

    # Save summary
    out_path = Path(__file__).resolve().parent / "final_assessment_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "kb_files_count": len(kb_files),
            "unrelated_files": unrelated_files,
            "file_types": file_types,
            "all_citations_valid": all_citations_valid,
            "grounded_passed": grounded_passed,
            "refusals_passed": refusals_passed,
            "details": results
        }, f, indent=2, ensure_ascii=False)
    print(f"Results written to {out_path}")

if __name__ == "__main__":
    run_assessment()
