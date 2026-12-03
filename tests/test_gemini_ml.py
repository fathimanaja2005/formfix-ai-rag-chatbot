import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import FormFixRAG, SYSTEM_PROMPT_TEMPLATE
from ingest import load_single_document

rag = FormFixRAG()

# Let's test with real document chunks from Income Certificate
doc = load_single_document("knowledge_base/01_kerala_income_certificate.txt")[0]
context = f"""[REFERENCE DOCUMENT 1]
Citation Number: [1]
Document Title: Kerala Income Certificate Application Guide
File: 01_kerala_income_certificate.txt
Location: Section: 3. Required Document Checklist / ആവശ്യമായ രേഖകൾ
Exact Excerpt:
\"\"\"
To apply for a sample Income Certificate, the applicant should prepare:
1. Proof of Identity: Aadhaar Card, Voter ID, or Ration Card (തിരിച്ചറിയൽ കാർഡ്).
2. Proof of Address: Recent utility bill, land tax receipt, or Ration Card (മേൽവിലാസം തെളിയിക്കുന്ന രേഖ).
3. Proof of Income:
   - For salaried persons: Recent salary certificate from employer or Form 16.
   - For daily wage / self-employed: Self-declaration of monthly income with local verification.
   - For pensioners: Pension payment order or passbook copy.
4. Land ownership documents: Basic tax receipt (ഭൂനികുതി രസീത്) if agricultural income exists.
5. Passport size photograph of the applicant.
\"\"\""""

q = "കേരള വരുമാന സർട്ടിഫിക്കറ്റിന് എന്തെല്ലാം രേഖകൾ വേണം?"

prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context, question=q)
print("=== TESTING GEMINI GENERATION ===")
resp = rag._llm.invoke(prompt)
print(resp.content)
