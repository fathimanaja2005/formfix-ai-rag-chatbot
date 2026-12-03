import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import FormFixRAG

rag = FormFixRAG()
res = rag.ask("കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം?", k=5, user_lang="ml")
print("ANSWER:\n", res["answer"])
print("\nSOURCES:")
for s in res["sources"]:
    print(f"[{s['citation_id']}] {s['file_name']} | {s['location']} | score: {s['score']:.4f}")
    print(f"  snippet: {s['snippet'][:120]}")
