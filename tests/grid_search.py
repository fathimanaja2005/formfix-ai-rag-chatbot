import os
import sys
import shutil
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest import (
    load_all_documents,
    split_documents,
    get_embedding_model,
    DEFAULT_KB_DIR,
)
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

TEST_QUESTIONS = [
    # English Answerable
    {"id": "EN-1", "q": "What documents are required as proof of income for salaried persons when applying for a Kerala Income Certificate?", "type": "answerable", "expected_doc": "01_kerala_income_certificate"},
    {"id": "EN-2", "q": "What should an applicant bring on the day of their appointment at the Passport Seva Kendra?", "type": "answerable", "expected_doc": "04_indian_passport_guide"},
    {"id": "EN-3", "q": "Can a learner licence holder drive a vehicle alone without an instructor?", "type": "answerable", "expected_doc": "05_driving_licence_guide"},
    {"id": "EN-4", "q": "Under which legal rule are documents issued via DigiLocker treated at par with original physical documents?", "type": "answerable", "expected_doc": "06_digilocker_guidance"},

    # Malayalam Answerable
    {"id": "ML-1", "q": "നേറ്റിവിറ്റി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് അപേക്ഷകൻ ഹാജരാക്കേണ്ട പ്രധാന രേഖകൾ എന്തൊക്കെയാണ്?", "type": "answerable", "expected_doc": "03_kerala_nativity_certificate"},
    {"id": "ML-2", "q": "ഡിജിലോക്കറിലെ ഡിജിറ്റൽ ഡ്രൈവിംഗ് ലൈസൻസ് ട്രാഫിക് പോലീസും മോട്ടോർ വാഹന വകുപ്പും സ്വീകരിക്കുമോ?", "type": "answerable", "expected_doc": "06_digilocker_guidance"},
    {"id": "ML-3", "q": "കേരളത്തിൽ ജാതി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് വില്ലേജ് ഓഫീസർ നടത്തുന്ന പരിശോധനകൾ എന്തൊക്കെയാണ്?", "type": "answerable", "expected_doc": "02_kerala_caste_certificate"},
    {"id": "ML-4", "q": "വരുമാന സർട്ടിഫിക്കറ്റ് അപേക്ഷ നിരസിക്കപ്പെട്ടാൽ ആർക്കാണ് അപ്പീൽ നൽകേണ്ടത്?", "type": "answerable", "expected_doc": "01_kerala_income_certificate"},

    # Out-of-Domain Refusal
    {"id": "OOD-1", "q": "How do I apply for a tourist visa to visit Japan from India?", "type": "unanswerable", "expected_doc": None},
    {"id": "OOD-2", "q": "What are the latest income tax slab rates under the new tax regime for 2026?", "type": "unanswerable", "expected_doc": None},
    {"id": "OOD-3", "q": "അമേരിക്കയിലേക്ക് പോകാനുള്ള എച്ച്1ബി വിസ ലഭിക്കാൻ എന്തൊക്കെ നിബന്ധനകളാണ് ഉള്ളത്?", "type": "unanswerable", "expected_doc": None},
    {"id": "OOD-4", "q": "Can I replace an Indian passport with an Aadhaar card to travel internationally?", "type": "unanswerable", "expected_doc": None},
]

def eval_config(raw_docs, emb, emb_name, chunk_size, chunk_overlap, space, k):
    chunks = split_documents(raw_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    temp_dir = tempfile.mkdtemp()
    try:
        vs = Chroma.from_documents(
            documents=chunks,
            embedding=emb,
            persist_directory=temp_dir,
            collection_name="grid_col",
            collection_metadata={"hnsw:space": space}
        )
        
        top1 = 0
        topk = 0
        rrs = []
        
        for item in TEST_QUESTIONS:
            if item["type"] != "answerable":
                continue
            expected = item["expected_doc"]
            res = vs.similarity_search(item["q"], k=k)
            rank = 0
            for r_idx, doc in enumerate(res, 1):
                if expected in doc.metadata.get("source", ""):
                    rank = r_idx
                    break
            if rank == 1:
                top1 += 1
            if rank > 0 and rank <= k:
                topk += 1
                rrs.append(1.0 / rank)
            else:
                rrs.append(0.0)
                
        hit1 = top1 / 8.0
        hitk = topk / 8.0
        mrr = sum(rrs) / 8.0
        return {
            "emb": emb_name,
            "chunk_size": chunk_size,
            "overlap": chunk_overlap,
            "space": space,
            "k": k,
            "chunks_count": len(chunks),
            "top1": hit1,
            "topk": hitk,
            "mrr": mrr
        }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

if __name__ == "__main__":
    raw_docs = load_all_documents(DEFAULT_KB_DIR)
    
    emb_minilm = get_embedding_model("all-MiniLM-L6-v2")
    emb_multi = HuggingFaceEmbeddings(
        model_name="paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    
    configs = [
        # Baseline
        (emb_minilm, "all-MiniLM-L6-v2", 750, 120, "l2", 4),
        (emb_minilm, "all-MiniLM-L6-v2", 750, 120, "cosine", 4),
        
        # MiniLM with different chunk sizes
        (emb_minilm, "all-MiniLM-L6-v2", 600, 100, "cosine", 4),
        (emb_minilm, "all-MiniLM-L6-v2", 500, 80, "cosine", 4),
        (emb_minilm, "all-MiniLM-L6-v2", 600, 100, "cosine", 5),
        
        # Multilingual with different chunk sizes
        (emb_multi, "multilingual-MiniLM-L12-v2", 750, 120, "cosine", 4),
        (emb_multi, "multilingual-MiniLM-L12-v2", 600, 100, "cosine", 4),
        (emb_multi, "multilingual-MiniLM-L12-v2", 500, 80, "cosine", 4),
        (emb_multi, "multilingual-MiniLM-L12-v2", 500, 80, "cosine", 5),
        (emb_multi, "multilingual-MiniLM-L12-v2", 650, 120, "cosine", 5),
    ]
    
    print(f"{'Embedding':<28} | {'Chunk':<6} | {'Over':<5} | {'Space':<6} | {'k':<2} | {'Chunks':<6} | {'Top-1':<7} | {'Top-k':<7} | {'MRR':<6}")
    print("-" * 88)
    
    for emb, name, c_sz, c_ov, sp, k in configs:
        res = eval_config(raw_docs, emb, name, c_sz, c_ov, sp, k)
        print(f"{res['emb']:<28} | {res['chunk_size']:<6} | {res['overlap']:<5} | {res['space']:<6} | {res['k']:<2} | {res['chunks_count']:<6} | {res['top1']*100:>5.1f}% | {res['topk']*100:>5.1f}% | {res['mrr']:>5.3f}")
