import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import FormFixRAG, SYSTEM_PROMPT_TEMPLATE

rag = FormFixRAG()

context = """[REFERENCE DOCUMENT 1]
Citation Number: [1]
Document Title: Kerala Income Certificate Application Guide
File: 01_kerala_income_certificate.txt
Location: Section: 3. Required Document Checklist
Exact Excerpt:
\"\"\"
Proof of Identity: Aadhaar Card, Voter ID.
\"\"\""""

q = "ജപ്പാൻ ടൂറിസ്റ്റ് വിസയ്ക്ക് എങ്ങനെ അപേക്ഷിക്കാം?"

prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context, question=q)
resp = rag._llm.invoke(prompt)
print("=== UNSUPPORTED MALAYALAM GENERATION ===")
if isinstance(resp.content, list):
    print("".join([item["text"] for item in resp.content if "text" in item]))
else:
    print(resp.content)
