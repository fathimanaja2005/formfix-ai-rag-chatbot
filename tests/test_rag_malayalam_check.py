import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import FormFixRAG

rag = FormFixRAG()

q = "കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം?"
res = rag.ask(q, k=5, similarity_threshold=None)
print("--- ANSWER ---")
print(res['answer'])
print("\n--- SOURCES RETRIEVED ---")
for s in res['sources']:
    print(s['citation_id'], s['file_name'], s['page_or_section'], f"{s['score']:.4f}")
