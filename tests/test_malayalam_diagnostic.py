import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import FormFixRAG, is_malayalam_text

rag = FormFixRAG()

questions = [
    "കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം?",
    "പുതിയ പാസ്‌പോർട്ടിന് അപേക്ഷിക്കാനുള്ള നടപടിക്രമങ്ങൾ എന്തൊക്കെയാണ്?",
    "ലേണേഴ്സ് ലൈസൻസുമായി തനിച്ച് വാഹനം ഓടിക്കാൻ അനുവാദമുണ്ടോ?",
    "ഡിജിലോക്കറിലെ ഡ്രൈവിംഗ് ലൈസൻസ് ട്രാഫിക് പോലീസ് സ്വീകരിക്കുമോ?",
    "നേറ്റിവിറ്റി സർട്ടിഫിക്കറ്റ് ലഭിക്കുന്നതിന് ജനന സർട്ടിഫിക്കറ്റ് നിർബന്ധമാണോ?",
    "സർക്കാർ പോർട്ടലിൽ അപ്‌ലോഡ് ചെയ്യുന്ന രേഖകൾ ഏത് ഫോർമാറ്റിലും സൈസിലും ആയിരിക്കണം?",
    "ജാതി സർട്ടിഫിക്കറ്റിന് അപേക്ഷിക്കാൻ എന്തൊക്കെ രേഖകൾ വേണം?"
]

print("=== DIAGNOSING MALAYALAM RETRIEVAL ===")
for q in questions:
    print(f"\nQuestion: {q}")
    print(f"is_malayalam_text: {is_malayalam_text(q)}")
    
    # Check raw similarity search with relevance scores without threshold
    raw_scores = rag._vector_store.similarity_search_with_relevance_scores(q, k=5)
    print("Raw ChromaDB scores (top 5):")
    for doc, score in raw_scores:
        fn = doc.metadata.get("file_name", "unknown")
        print(f"  {score:.4f} | {fn} | {doc.page_content[:60]}...")
        
    filtered_docs = rag.retrieve_context(q, k=5, score_threshold=0.20)
    print(f"Retrieved after 0.20 threshold: {len(filtered_docs)} docs")

    # Now let's test rag.ask()
    res = rag.ask(q)
    print(f"Answer snippet: {res['answer'][:150]}...")
    print(f"Sources count: {len(res['sources'])}")
