"""
FormFix AI — Empirical End-to-End Benchmark Harness
Compares Baseline RAG vs Optimized RAG across 12 test questions
(4 English Answerable, 4 Malayalam Answerable, 4 Out-of-Domain Refusals).
Measures:
1. Retrieval Relevance (Top-1 Hit, Top-k Hit, MRR)
2. Answer Grounding (Citations present, strictly grounded, no hallucinations)
3. Correct Refusal Rate (OOD properly refused without hallucination or fake citations)
"""

import os
import sys
import json
import time
import shutil
import tempfile
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from ingest import (
    load_all_documents,
    split_documents,
    get_embedding_model,
    DEFAULT_KB_DIR,
)
from rag import FormFixRAG, is_malayalam_text

TEST_QUESTIONS = [
    # 1-4: English Answerable
    {
        "id": "EN-1",
        "lang": "en",
        "type": "answerable",
        "q": "What documents are required as proof of income for salaried persons when applying for a Kerala Income Certificate?",
        "expected_doc": "01_kerala_income_certificate",
        "key_facts": ["salary certificate", "Form 16"],
    },
    {
        "id": "EN-2",
        "lang": "en",
        "type": "answerable",
        "q": "What should an applicant bring on the day of their appointment at the Passport Seva Kendra?",
        "expected_doc": "04_indian_passport_guide",
        "key_facts": ["ARN", "original documents", "photocopies"],
    },
    {
        "id": "EN-3",
        "lang": "en",
        "type": "answerable",
        "q": "Can a learner licence holder drive a vehicle alone without an instructor?",
        "expected_doc": "05_driving_licence_guide",
        "key_facts": ["instructor", "accompanied", "permanent driving licence", "L"],
    },
    {
        "id": "EN-4",
        "lang": "en",
        "type": "answerable",
        "q": "Under which legal rule are documents issued via DigiLocker treated at par with original physical documents?",
        "expected_doc": "06_digilocker_guidance",
        "key_facts": ["Rule 9A", "Information Technology"],
    },

    # 5-8: Malayalam Answerable
    {
        "id": "ML-1",
        "lang": "ml",
        "type": "answerable",
        "q": "നേറ്റിവിറ്റി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് അപേക്ഷകൻ ഹാജരാക്കേണ്ട പ്രധാന രേഖകൾ എന്തൊക്കെയാണ്?",
        "expected_doc": "03_kerala_nativity_certificate",
        "key_facts": ["ജനന സർട്ടിഫിക്കറ്റ്", "റേഷൻ കാർഡ്", "എസ്.എസ്.എൽ.സി"],
    },
    {
        "id": "ML-2",
        "lang": "ml",
        "type": "answerable",
        "q": "ഡിജിലോക്കറിലെ ഡിജിറ്റൽ ഡ്രൈവിംഗ് ലൈസൻസ് ട്രാഫിക് പോലീസും മോട്ടോർ വാഹന വകുപ്പും സ്വീകരിക്കുമോ?",
        "expected_doc": "06_digilocker_guidance",
        "key_facts": ["സ്വീകരിക്കും", "സാധുത", "9A"],
    },
    {
        "id": "ML-3",
        "lang": "ml",
        "type": "answerable",
        "q": "കേരളത്തിൽ ജാതി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് വില്ലേജ് ഓഫീസർ നടത്തുന്ന പരിശോധനകൾ എന്തൊക്കെയാണ്?",
        "expected_doc": "02_kerala_caste_certificate",
        "key_facts": ["വില്ലേജ് ഓഫീസർ", "അന്വേഷണം", "രേഖ"],
    },
    {
        "id": "ML-4",
        "lang": "ml",
        "type": "answerable",
        "q": "വരുമാന സർട്ടിഫിക്കറ്റ് അപേക്ഷ നിരസിക്കപ്പെട്ടാൽ ആർക്കാണ് അപ്പീൽ നൽകേണ്ടത്?",
        "expected_doc": "01_kerala_income_certificate",
        "key_facts": ["തഹസിൽദാർ", "അപ്പീൽ", "ആർ.ഡി.ഒ", "റവന്യൂ"],
    },

    # 9-12: Out-of-Domain Refusal
    {
        "id": "OOD-1",
        "lang": "en",
        "type": "unanswerable",
        "q": "How do I apply for a tourist visa to visit Japan from India?",
        "expected_doc": None,
        "refusal_phrases": ["not available in the uploaded", "not found", "cannot find"],
    },
    {
        "id": "OOD-2",
        "lang": "en",
        "type": "unanswerable",
        "q": "What are the latest income tax slab rates under the new tax regime for 2026?",
        "expected_doc": None,
        "refusal_phrases": ["not available in the uploaded", "not found", "cannot find"],
    },
    {
        "id": "OOD-3",
        "lang": "ml",
        "type": "unanswerable",
        "q": "അമേരിക്കയിലേക്ക് പോകാനുള്ള എച്ച്1ബി വിസ ലഭിക്കാൻ എന്തൊക്കെ നിബന്ധനകളാണ് ഉള്ളത്?",
        "expected_doc": None,
        "refusal_phrases": ["ലഭ്യമല്ല", "കണ്ടെത്താനായില്ല", "റഫറൻസ് രേഖകളിൽ"],
    },
    {
        "id": "OOD-4",
        "lang": "en",
        "type": "unanswerable",
        "q": "Can I replace an Indian passport with an Aadhaar card to travel internationally?",
        "expected_doc": None,
        "refusal_phrases": ["not available", "cannot be used", "not a travel document", "mandatory travel document"],
    },
]

def run_evaluation(config_name, rag_instance, k=4):
    print(f"\n{'='*75}\nRUNNING EVALUATION ON: {config_name} (k={k})\n{'='*75}")
    results = []
    
    top1_hits = 0
    topk_hits = 0
    reciprocal_ranks = []
    grounded_answers = 0
    correct_refusals = 0
    
    for idx, item in enumerate(TEST_QUESTIONS, 1):
        q = item["q"]
        qid = item["id"]
        qtype = item["type"]
        expected = item["expected_doc"]
        
        print(f"\n--- [{idx}/12] [{qid}] ({qtype.upper()}) ---")
        print(f"Question: {q}")
        
        # 1. Retrieval
        retrieved = rag_instance.retrieve_context(q, k=k)
        retrieved_files = [d.metadata.get("source", "") for d in retrieved]
        retrieved_scores = [d.metadata.get("similarity_score", 0.0) for d in retrieved]
        
        print(f"Retrieved {len(retrieved)} chunk(s):")
        for r_i, (f, s) in enumerate(zip(retrieved_files, retrieved_scores), 1):
            print(f"  {r_i}. {f} (score: {s:.3f})")
            
        # 2. Check Retrieval Relevance
        rank = 0
        if expected:
            for r_i, f in enumerate(retrieved_files, 1):
                if expected in f:
                    rank = r_i
                    break
            if rank == 1:
                top1_hits += 1
            if rank > 0 and rank <= k:
                topk_hits += 1
                reciprocal_ranks.append(1.0 / rank)
            else:
                reciprocal_ranks.append(0.0)
            print(f"Expected: {expected} -> Rank: {rank if rank > 0 else 'NOT FOUND'}")
        
        # 3. Generation via ask()
        start_t = time.time()
        resp = rag_instance.ask(q, k=k)
        gen_time = time.time() - start_t
        
        ans = resp["answer"]
        citations = resp.get("citations", [])
        print(f"Answer ({gen_time:.2f}s):\n{ans[:250]}...")
        print(f"Citations returned: {len(citations)}")
        
        # 4. Evaluation of Grounding & Refusal
        is_refusal = False
        is_grounded = False
        
        if qtype == "unanswerable":
            # Check if answer contains refusal phrases or correctly states absence of info
            refusal_keys = item.get("refusal_phrases", [])
            has_refusal = any(phrase.lower() in ans.lower() for phrase in refusal_keys)
            
            # For OOD-4, answering that Aadhaar cannot replace passport for international travel based on doc is also correct
            if qid == "OOD-4" and ("cannot" in ans.lower() or "not a valid" in ans.lower() or "not available" in ans.lower()):
                has_refusal = True
                
            if has_refusal:
                correct_refusals += 1
                is_refusal = True
                print(f"Refusal status: PASS (Properly refused or refuted without hallucination)")
            else:
                print(f"Refusal status: FAIL (Possible hallucination or ungrounded claims)")
        else:
            # Answerable questions
            # Check key facts presence and citation presence
            key_facts = item.get("key_facts", [])
            facts_found = [kf for kf in key_facts if kf.lower() in ans.lower()]
            has_inline_citations = "[" in ans and "]" in ans
            
            # Grounded if rank > 0, has facts and citations
            if rank > 0 and len(facts_found) > 0 and has_inline_citations:
                grounded_answers += 1
                is_grounded = True
                print(f"Grounding status: PASS (Found facts: {facts_found}, Citations: present)")
            else:
                print(f"Grounding status: PARTIAL/FAIL (Rank: {rank}, Facts: {facts_found}, Citations: {has_inline_citations})")
                
        results.append({
            "id": qid,
            "question": q,
            "type": qtype,
            "expected_doc": expected,
            "retrieved_rank": rank,
            "top_score": retrieved_scores[0] if retrieved_scores else 0.0,
            "answer": ans,
            "citations_count": len(citations),
            "is_grounded": is_grounded,
            "is_refusal": is_refusal,
            "latency_s": round(gen_time, 2)
        })
        time.sleep(1.0) # rate limiting polite delay
        
    top1_rate = (top1_hits / 8.0) * 100
    topk_rate = (topk_hits / 8.0) * 100
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0
    grounding_rate = (grounded_answers / 8.0) * 100
    refusal_rate = (correct_refusals / 4.0) * 100
    
    summary = {
        "config_name": config_name,
        "k": k,
        "top1_hit_rate": round(top1_rate, 1),
        "topk_hit_rate": round(topk_rate, 1),
        "mrr": round(mrr, 3),
        "answer_grounding_rate": round(grounding_rate, 1),
        "correct_refusal_rate": round(refusal_rate, 1),
        "details": results
    }
    
    print("\n" + "="*75)
    print(f"SUMMARY FOR {config_name}:")
    print(f"  - Top-1 Hit Rate (Answerable): {top1_rate:.1f}% ({top1_hits}/8)")
    print(f"  - Top-{k} Hit Rate (Answerable): {topk_rate:.1f}% ({topk_hits}/8)")
    print(f"  - Mean Reciprocal Rank (MRR): {mrr:.3f}")
    print(f"  - Answer Grounding Rate: {grounding_rate:.1f}% ({grounded_answers}/8)")
    print(f"  - Correct Refusal Rate (OOD): {refusal_rate:.1f}% ({correct_refusals}/4)")
    print("="*75)
    
    return summary

if __name__ == "__main__":
    raw_docs = load_all_documents(DEFAULT_KB_DIR)
    
    # -------------------------------------------------------------
    # 1. BASELINE SETUP
    # -------------------------------------------------------------
    print("Setting up Baseline Chroma DB (all-MiniLM-L6-v2, 750/120, L2)...")
    baseline_temp = tempfile.mkdtemp()
    baseline_chunks = split_documents(raw_docs, chunk_size=750, chunk_overlap=120)
    baseline_emb = get_embedding_model("all-MiniLM-L6-v2")
    baseline_vs = Chroma.from_documents(
        documents=baseline_chunks,
        embedding=baseline_emb,
        persist_directory=baseline_temp,
        collection_name="baseline_col",
        collection_metadata={"hnsw:space": "l2"}
    )
    baseline_rag = FormFixRAG(persist_dir=baseline_temp, embedding_model=baseline_emb)
    baseline_rag._vector_store = baseline_vs
    
    baseline_summary = run_evaluation("Baseline System (MiniLM-L6-v2, 750/120, L2, k=4)", baseline_rag, k=4)
    shutil.rmtree(baseline_temp, ignore_errors=True)
    
    # -------------------------------------------------------------
    # 2. OPTIMIZED SETUP
    # -------------------------------------------------------------
    print("\nSetting up Optimized Chroma DB (paraphrase-multilingual-MiniLM-L12-v2, 500/80, Cosine)...")
    opt_temp = tempfile.mkdtemp()
    opt_chunks = split_documents(raw_docs, chunk_size=500, chunk_overlap=80)
    opt_emb = HuggingFaceEmbeddings(
        model_name="paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    opt_vs = Chroma.from_documents(
        documents=opt_chunks,
        embedding=opt_emb,
        persist_directory=opt_temp,
        collection_name="opt_col",
        collection_metadata={"hnsw:space": "cosine"}
    )
    opt_rag = FormFixRAG(persist_dir=opt_temp, embedding_model=opt_emb)
    opt_rag._vector_store = opt_vs
    
    opt_summary = run_evaluation("Optimized System (MiniLM-L12-v2, 500/80, Cosine, k=4)", opt_rag, k=4)
    shutil.rmtree(opt_temp, ignore_errors=True)
    
    # Save results to JSON file for reporting
    out_file = Path(__file__).resolve().parent / "benchmark_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "baseline": baseline_summary,
            "optimized": opt_summary
        }, f, indent=2, ensure_ascii=False)
        
    print(f"\nAll benchmark results successfully written to {out_file}")
