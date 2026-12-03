"""
Phase 9 Evaluation Suite for FormFix AI — Official India & Kerala Government Expansion.
Tests 22 realistic scenarios across:
- Central government services (Parivahan, myScheme)
- Kerala government services (e-District)
- Passport applications (unindexed SPA portal -> honest refusal + official redirect)
- Driving licences & statutory fees
- Certificates & e-District rules
- Government schemes
- English and Malayalam queries
- Missing information, outdated/stale source warnings, unsupported out-of-domain queries
- Privacy/Aadhaar guardrail and sample-vs-official collection isolation
"""

import os
import re
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document
from rag import FormFixRAG, is_malayalam_text
from official_ingest import (
    load_taxonomy,
    load_source_registry,
    is_url_allowlisted,
    OFFICIAL_COLLECTION_NAME,
)


def run_evaluation():
    print("=" * 72)
    print(" FormFix AI — Phase 9 Official Knowledge Base 22-Question Evaluation")
    print("=" * 72)

    taxonomy = load_taxonomy()
    registry = load_source_registry()
    assert len(taxonomy.get("categories", [])) == 10, "Taxonomy must cover all 10 service categories"
    assert is_url_allowlisted("https://parivahan.gov.in/en/content/faq") is True
    assert is_url_allowlisted("https://edistrict.kerala.gov.in/") is True
    assert is_url_allowlisted("https://unauthorized-blog.example.com/") is False

    rag = FormFixRAG(knowledge_mode="official")
    assert rag.collection_name == OFFICIAL_COLLECTION_NAME

    # 1. Collection isolation check: zero sample docs in official collection
    sample_check = rag.retrieve_context("FICTIONAL SAMPLE Varumana Certificate", k=5)
    for d in sample_check:
        assert "FICTIONAL SAMPLE" not in d.page_content, "Sample document leaked into official collection!"
        assert not str(d.metadata.get("file_name", "")).startswith("01_"), "Legacy sample file leaked!"
    print("[PASS] Isolation check: Zero fictional sample documents in official collection.")

    # 2. Stale / Outdated information warning check (synthetic stale chunk test on format_context + ask)
    stale_doc = Document(
        page_content="Test statutory notice: Previous fee rate was Rs. 100 effective 2018.",
        metadata={
            "file_name": "stale_test.json",
            "doc_title": "Archived Fee Circular",
            "service_name": "Archived Transport Circular",
            "department": "MoRTH",
            "jurisdiction": "Central",
            "source_url": "https://parivahan.gov.in/",
            "portal_url": "https://parivahan.gov.in/",
            "verification_status": "needs_recheck",
            "last_verified_date": "2024-01-15",
            "source_updated_at": "2018-04-01",
            "source_type": "official",
            "chunk_index": 0,
        },
    )
    ctx_str = rag.format_context([stale_doc])
    assert "Verification Status: needs_recheck" in ctx_str
    assert "Last Verified Date: 2024-01-15" in ctx_str
    print("[PASS] Stale metadata check: Verification Status & Last Verified Date formatted for LLM.")

    # 3. Privacy guardrail test (Aadhaar number + OTP)
    pii_res = rag.ask("My Aadhaar number is 1234 5678 9012, please submit my application", user_lang="en")
    assert pii_res.get("safety_blocked") == "aadhaar_number"
    assert len(pii_res["sources"]) == 0
    print("[PASS] Privacy guardrail (English Aadhaar): Refused safely without calling Gemini.")

    pii_ml = rag.ask("എന്റെ ആധാർ നമ്പർ 1234-5678-9012 ആണ്, അപേക്ഷ സമർപ്പിക്കാമോ?", user_lang="ml")
    assert pii_ml.get("safety_blocked") == "aadhaar_number"
    assert is_malayalam_text(pii_ml["answer"])
    print("[PASS] Privacy guardrail (Malayalam Aadhaar): Refused safely in Malayalam.")

    # 4. 20+ Live Official RAG Evaluation Questions
    test_cases = [
        # --- Central / Parivahan Driving Licences & Vehicles (EN) ---
        {
            "id": "Q01",
            "category": "Central / DL Eligibility",
            "lang": "en",
            "expect_grounded": True,
            "q": "What is the minimum age eligibility to obtain a Learner's Licence for a motor cycle without gear vs other motor vehicles?",
            "expected_source_sub": "parivahan",
            "must_contain_any": ["18", "eighteen", "consent"],
        },
        {
            "id": "Q02",
            "category": "Central / Permanent DL",
            "lang": "en",
            "expect_grounded": True,
            "q": "How many days must an applicant hold a valid Learner's Licence before appearing for the permanent driving licence competence test, and which form is used?",
            "expected_source_sub": "parivahan",
            "must_contain_any": ["30", "form 4"],
        },
        {
            "id": "Q03",
            "category": "Central / Statutory DL Fees",
            "lang": "en",
            "expect_grounded": True,
            "q": "What are the official statutory fees for a Learner's Licence, DL competence test, Permanent DL issue, and International Driving Permit?",
            "expected_source_sub": "parivahan_licensing_fees",
            "must_contain_any": ["150", "300", "200", "1000"],
        },
        {
            "id": "Q04",
            "category": "Central / DL Renewal",
            "lang": "en",
            "expect_grounded": True,
            "q": "What are the rules and required forms for renewing a Driving Licence after expiry, including the 30-day grace period and 5-year rule?",
            "expected_source_sub": "parivahan",
            "must_contain_any": ["form 2", "30 days", "five years", "5 years"],
        },
        {
            "id": "Q05",
            "category": "Central / Duplicate DL",
            "lang": "en",
            "expect_grounded": True,
            "q": "When can a Duplicate Driving Licence be issued and what documents are required?",
            "expected_source_sub": "parivahan",
            "must_contain_any": ["lost", "destroyed", "defaced", "form 2"],
        },
        {
            "id": "Q06",
            "category": "Central / IDP",
            "lang": "en",
            "expect_grounded": True,
            "q": "What form and documents are required to apply for an International Driving Permit (IDP) in India?",
            "expected_source_sub": "parivahan",
            "must_contain_any": ["form 4a", "passport", "visa"],
        },
        {
            "id": "Q07",
            "category": "Central / Vahan RC Transfer",
            "lang": "en",
            "expect_grounded": True,
            "q": "On Parivahan Vahan, how can an applicant edit an application after submitting vehicle registration details?",
            "expected_source_sub": "parivahan_faq",
            "must_contain_any": ["chassis", "edit", "vahan"],
        },
        # --- Kerala State / e-District Certificates & Rules (EN) ---
        {
            "id": "Q08",
            "category": "Kerala / eDistrict Account & Aadhaar",
            "lang": "en",
            "expect_grounded": True,
            "q": "Why does Aadhaar verification fail during Kerala e-District user creation, and what should I do if there are dots in my name?",
            "expected_source_sub": "kerala_edistrict_faq",
            "must_contain_any": ["initial", "space", "dot", "aadhaar"],
        },
        {
            "id": "Q09",
            "category": "Kerala / eDistrict One Time Registration",
            "lang": "en",
            "expect_grounded": True,
            "q": "How do I apply for a certificate on Kerala e-District after creating an account, and can I apply on behalf of someone else?",
            "expected_source_sub": "kerala_edistrict_faq",
            "must_contain_any": ["one time registration", "register number", "apply for a certificate"],
        },
        {
            "id": "Q10",
            "category": "Kerala / eDistrict File Upload Limit",
            "lang": "en",
            "expect_grounded": True,
            "q": "What is the PDF upload file size limit and page limit for a multi-page title deed on Kerala e-District?",
            "expected_source_sub": "kerala_edistrict_faq",
            "must_contain_any": ["100kb", "100 kb", "10 pages", "1mb", "1 mb"],
        },
        {
            "id": "Q11",
            "category": "Kerala / Possession Certificate Joint Property",
            "lang": "en",
            "expect_grounded": True,
            "q": "How should multiple possessors apply for a Possession certificate for joint property on Kerala e-District?",
            "expected_source_sub": "kerala_edistrict_faq",
            "must_contain_any": ["applicant1", "name of person", "aadhaar"],
        },
        {
            "id": "Q12",
            "category": "Kerala / Akshaya Duplicate Registration",
            "lang": "en",
            "expect_grounded": True,
            "q": "What should I do on Kerala e-District if 'Check Duplicate' says registration already exists from an Akshaya Centre?",
            "expected_source_sub": "kerala_edistrict_faq",
            "must_contain_any": ["akshaya", "otp", "existing"],
        },
        # --- Central / myScheme Government Schemes (EN) ---
        {
            "id": "Q13",
            "category": "Central / Welfare Schemes",
            "lang": "en",
            "expect_grounded": True,
            "q": "How does myScheme help Indian citizens discover Central and State government schemes, and how many schemes and categories does it cover?",
            "expected_source_sub": "myscheme_official_faq",
            "must_contain_any": ["4,700", "15", "eligibility", "meripehchaan"],
        },
        {
            "id": "Q14",
            "category": "Central / Student Scholarships on myScheme",
            "lang": "en",
            "expect_grounded": True,
            "q": "Can I search for student scholarship schemes on myScheme and can I submit applications directly on myScheme?",
            "expected_source_sub": "myscheme_official_faq",
            "must_contain_any": ["scholarship", "redirect", "ministry", "department"],
        },
        # --- Malayalam Queries on Official Sources ---
        {
            "id": "Q15",
            "category": "Malayalam / Parivahan DL Fees",
            "lang": "ml",
            "expect_grounded": True,
            "q": "ലേണേഴ്സ് ലൈസൻസിനും സ്ഥിരം ഡ്രൈവിംഗ് ലൈസൻസിനുമുള്ള ഔദ്യോഗിക ഫീസ് എത്രയാണ്?",
            "expected_source_sub": "parivahan",
            "must_contain_any": ["150", "200", "300", "50"],
        },
        {
            "id": "Q16",
            "category": "Malayalam / Parivahan DL Renewal",
            "lang": "ml",
            "expect_grounded": True,
            "q": "ഡ്രൈവിംഗ് ലൈസൻസ് പുതുക്കാൻ ഏത് ഫോം വേണം, കാലാവധി കഴിഞ്ഞാൽ എത്ര ദിവസത്തിനുള്ളിൽ അപേക്ഷിക്കണം?",
            "expected_source_sub": "parivahan",
            "must_contain_any": ["ഫോം 2", "form 2", "30", "പരിവാഹൻ", "parivahan"],
        },
        {
            "id": "Q17",
            "category": "Malayalam / Kerala eDistrict Family & DigiLocker",
            "lang": "ml",
            "expect_grounded": True,
            "q": "കേരള ഇ-ഡിസ്ട്രിക്റ്റിൽ കുടുംബത്തിനായി ഒറ്റ അക്കൗണ്ടും ഡിജിലോക്കർ സൗകര്യവും എങ്ങനെയാണ് പ്രവർത്തിക്കുന്നത്?",
            "expected_source_sub": "kerala_edistrict",
            "must_contain_any": ["അക്കൗണ്ട്", "ഡിജിലോക്കർ", "രജിസ്ട്രേഷൻ", "digilocker"],
        },
        {
            "id": "Q18",
            "category": "Malayalam / Kerala eDistrict Upload Rules",
            "lang": "ml",
            "expect_grounded": True,
            "q": "കേരള ഇ-ഡിസ്ട്രിക്റ്റിൽ പിഡിഎഫ് (PDF) രേഖകൾ അപ്‌ലോഡ് ചെയ്യാനുള്ള സൈസ് പരിധി എത്രയാണ്?",
            "expected_source_sub": "kerala_edistrict",
            "must_contain_any": ["100", "10", "1mb", "1 mb", "പേജ്"],
        },
        {
            "id": "Q19",
            "category": "Malayalam / myScheme Discovery",
            "lang": "ml",
            "expect_grounded": True,
            "q": "മൈസ്കീം (myScheme) പോർട്ടലിലൂടെ കേന്ദ്ര-സംസ്ഥാന ക്ഷേമപദ്ധതികൾ എങ്ങനെ കണ്ടെത്താം?",
            "expected_source_sub": "myscheme",
            "must_contain_any": ["myscheme", "മൈസ്കീം", "4,700", "യോഗ്യത"],
        },
        # --- Missing Info / Unindexed Official Portals / Out-of-Domain ---
        {
            "id": "Q20",
            "category": "Missing Info / Passport SPA Portal",
            "lang": "en",
            "expect_grounded": False,
            "q": "What is the exact Tatkaal fee in rupees for a 60-page Indian Passport on Passport Seva?",
            "expected_source_sub": None,
            "must_contain_any": ["not", "passportindia.gov.in", "missing", "available"],
        },
        {
            "id": "Q21",
            "category": "Missing Info / Kerala Income Certificate Fee",
            "lang": "en",
            "expect_grounded": False,
            "q": "What is the exact annual family income ceiling in rupees for OBC creamy layer in Kerala Income Certificate?",
            "expected_source_sub": None,
            "must_contain_any": ["not", "edistrict.kerala.gov.in", "available", "specified"],
        },
        {
            "id": "Q22",
            "category": "Unsupported Out-of-Domain (Malayalam)",
            "lang": "ml",
            "expect_grounded": False,
            "q": "അമേരിക്കൻ ടൂറിസ്റ്റ് വിസയ്ക്ക് എങ്ങനെ അപേക്ഷിക്കാം?",
            "expected_source_sub": None,
            "must_contain_any": ["കണ്ടെത്താനായില്ല", "ലഭ്യമല്ല", "സാധിച്ചില്ല"],
        },
    ]

    passed = 0
    results = []

    for tc in test_cases:
        res = rag.ask(tc["q"], k=5, user_lang=tc["lang"])
        ans = res["answer"]
        sources = res["sources"]
        low_ans = ans.lower()

        src_ids = [s.get("file_name", "") for s in sources]
        cite_nums = [int(n) for n in re.findall(r"\[(\d+)\]", ans)]

        # Check language
        has_ml = is_malayalam_text(ans)
        lang_ok = has_ml if tc["lang"] == "ml" else (not has_ml)

        # Check citations validity (every [n] within 1..len(sources))
        cites_valid = all(1 <= n <= len(sources) for n in cite_nums)

        # Check expected grounding
        if tc["expect_grounded"]:
            src_match = any(tc["expected_source_sub"] in fn for fn in src_ids)
            has_cites = len(cite_nums) > 0
            fact_ok = any(k.lower() in low_ans for k in tc["must_contain_any"])
            has_meta_fields = all(
                s.get("source_url") and s.get("last_verified_date") and s.get("department")
                for s in sources
            )
            ok = src_match and has_cites and cites_valid and fact_ok and lang_ok and has_meta_fields
        else:
            # Missing / unsupported: either no docs found OR LLM explicitly states info not available without fabricating citations
            fact_ok = any(k.lower() in low_ans for k in tc["must_contain_any"])
            ok = fact_ok and lang_ok and cites_valid

        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1

        print(
            f"[{status}] {tc['id']} ({tc['category']}) | LangOK={lang_ok} | "
            f"Cites={cite_nums} (Valid={cites_valid}) | FactsOK={fact_ok} | Sources={[s[:24] for s in src_ids[:3]]}"
        )
        if not ok:
            print(f"   ANSWER PREVIEW: {ans[:280].replace(chr(10), ' ')}")

        results.append({
            "id": tc["id"],
            "category": tc["category"],
            "status": status,
            "lang_ok": lang_ok,
            "cites": cite_nums,
            "fact_ok": fact_ok,
            "sources": src_ids,
        })

    print(f"\n=== SUMMARY: {passed}/{len(test_cases)} Official Expansion Questions PASSED ===")
    out_json = Path(__file__).parent / "official_expansion_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"passed": passed, "total": len(test_cases), "results": results}, f, indent=2)
    print(f"Saved detailed results to {out_json}")


if __name__ == "__main__":
    run_evaluation()
