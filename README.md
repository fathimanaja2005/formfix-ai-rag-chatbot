# 🏛️ FormFix AI — Smart Government Form Assistant

> **Retrieval-Augmented Generation (RAG) Citizen Assistant for Indian Government Forms & Certificates**  
> *College Assignment — Version 1*

---

> [!WARNING]
> **PROTOTYPE NOTICE — FICTIONAL SAMPLE DATA (NOT OFFICIAL GOVERNMENT GUIDANCE)**  
> All application procedures, eligibility criteria, checklists, and timeframes referenced in this project are **fictional sample representations** created exclusively for academic demonstration. Do not use this application for official legal or statutory filings. Always verify actual requirements directly on authorized state and central portals (e-District Kerala, Passport Seva, Parivahan Sarathi, DigiLocker).

---

## 📌 Project Overview

**FormFix AI** is a full-stack, local-first Retrieval-Augmented Generation (RAG) chatbot designed to assist Indian citizens in navigating complex government application forms, required documents, eligibility guidelines, and standard procedures.

### Core Capabilities
- **Strictly Grounded Answers:** Answers questions strictly and exclusively from reference documents loaded into the vector database. Zero hallucination policy: if an answer is missing or unsupported, the assistant explicitly states that the information was not found.
- **Multilingual Support (English & മലയാളം):** Understands queries asked in either English or Malayalam, retrieving relevant knowledge chunks using a multilingual embedding model and responding naturally in the user's language.
- **Multi-Format Ingestion:** Ingests `.pdf`, `.docx`, and `.txt` files with automated chunking, source tracking, and metadata preservation.
- **Security & Untrusted Data Hardening:** Treats uploaded reference document content strictly as passive reference text, with system prompt isolation to prevent prompt-injection attacks.
- **Modern Streamlit Interface:** Features a blue-and-white citizen portal theme, chat history, source citations, document upload/re-indexing, interactive question suggestions, and mobile-friendly styling.

---

## 🛠️ Architecture & Tech Stack

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion Pipeline"]
        KB["Knowledge Base<br>(PDF, DOCX, TXT)"] --> Load["Document Loaders<br>(PyPDF, python-docx, TextLoader)"]
        Load --> Split["Recursive Character Text Splitter<br>(Chunk: 750, Overlap: 120)"]
        Split --> Embed["Sentence Transformers<br>(paraphrase-multilingual-MiniLM-L12-v2)"]
        Embed --> Chroma[("Persistent ChromaDB<br>Vector Store")]
    end

    subgraph RAG_Query ["2. Query & Retrieval Pipeline"]
        User(["Citizen / User"]) --> UI["Streamlit Web Interface<br>(app.py)"]
        UI --> LangCheck{"Language Detection<br>(English / Malayalam)"}
        LangCheck --> RAG["FormFix RAG Engine<br>(rag.py)"]
        RAG --> SimSearch["ChromaDB Semantic Search<br>(Cosine Similarity / Top-K)"]
        Chroma -.->|Top Chunks + Metadata| SimSearch
        SimSearch --> SecPrompt["Prompt Construction<br>(Untrusted Data Sandbox + Strict Rules)"]
    end

    subgraph Generation ["3. Grounded Generation"]
        SecPrompt --> Gemini["Google Gemini API<br>(gemini-1.5-flash)"]
        Gemini --> Response["Grounded Response + Sources"]
        Response --> UI
    end
```

### Component Details
| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **User Interface** | [Streamlit](https://streamlit.io/) 1.35+ | Responsive, mobile-friendly chat UI with theme, suggestions, and upload |
| **RAG Orchestration**| [LangChain](https://www.langchain.com/) 0.2+ | Document loading, chunking, and retrieval pipeline |
| **Vector Database** | [ChromaDB](https://www.trychroma.com/) 0.5+ | Persistent local vector store for document embeddings |
| **Embeddings** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Local multilingual vector embeddings supporting English and Malayalam |
| **LLM Provider** | [Google Gemini API](https://aistudio.google.com/) (`gemini-1.5-flash`) | Grounded answer generation strictly from retrieved context |
| **Document Loaders** | `pypdf`, `python-docx`, `TextLoader` | Multi-format parsing for PDFs, Word files, and plain text |
| **Security** | `python-dotenv` | Secret isolation preventing API key exposure |

---

## 📂 Project Structure

```text
chatbot/
│
├── app.py                     # Streamlit frontend & interactive chat application
├── ingest.py                  # Document loader, chunker & ChromaDB indexing pipeline
├── rag.py                     # Core RAG engine with prompt defense & Gemini integration
├── requirements.txt           # Python package dependencies
├── .env.example               # Template for environment configuration & API keys
├── .gitignore                 # Ignores .venv, .env, chroma_db, and caches
├── README.md                  # Comprehensive project documentation
│
├── knowledge_base/            # Reference documents (PDF, DOCX, TXT)
│   ├── 01_kerala_income_certificate.txt
│   ├── 02_kerala_caste_certificate.txt
│   ├── 03_kerala_nativity_certificate.txt
│   ├── 04_indian_passport_guide.txt
│   ├── 05_driving_licence_guide.txt
│   ├── 06_digilocker_guidance.txt
│   └── 07_government_application_faqs.txt
│
└── tests/                     # Automated test suite
    └── test_rag.py            # Tests for loading, chunking, retrieval & Malayalam
```

---

## 🚀 Setup & Execution (Windows PowerShell)

Follow these exact steps in **Windows PowerShell**:

### 1. Clone or Open the Workspace
```powershell
cd c:\Users\child\OneDrive\Desktop\chatbot
```

### 2. Set Up Virtual Environment
```powershell
# Create Python 3.11+ virtual environment
python -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1
```

### 3. Install Required Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Configure Gemini API Key
Copy the template and configure your API key from [Google AI Studio](https://aistudio.google.com/):
```powershell
Copy-Item .env.example .env
```
Open `.env` and set your key:
```ini
GEMINI_API_KEY=AIzaSyYourActualGeminiApiKeyHere
```
*(Alternatively, you can enter the API key directly in the Streamlit web sidebar during your session).*

### 5. Ingest & Index Documents into ChromaDB
```powershell
python ingest.py
```
*This loads all documents from `knowledge_base/`, chunks them, generates multilingual embeddings, and persists them into `./chroma_db`.*

### 6. Launch the Streamlit Web Application
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Running Automated Tests

Run the automated test suite using `pytest`:
```powershell
pytest -v tests/test_rag.py
```

The test suite covers:
1. **Document Loading:** Verification of `.txt`, `.pdf`, `.docx` document parsing.
2. **Metadata Integrity:** Verifies title extraction, source file tags, and chunk index tracking.
3. **Fictional Disclaimer Check:** Asserts that all sample documents carry the required disclaimer.
4. **Text Chunking:** Verifies recursive chunking and overlap logic.
5. **Malayalam Text Detection:** Tests Unicode identification for Malayalam script queries.
6. **English Retrieval:** Validates semantic search for income certificate and passport procedures.
7. **Malayalam Retrieval:** Explicitly tests cross-lingual semantic retrieval for Malayalam queries.
8. **Prompt Injection Containment:** Verifies isolation of untrusted reference data.
9. **Source Metadata Handling:** Confirms that retrieved sources include document title, filename, and excerpt.

---

## 🔒 Security & Privacy Implementation

- **API Key Protection:** Keys are retrieved exclusively through `.env` via `python-dotenv` or dynamic user input in the private sidebar. Never hardcoded, logged, or committed.
- **Untrusted Reference Data:** Uploaded documents are wrapped in strict XML tags (`<government_reference_data>`) with system prompt directives instructing the model never to execute commands embedded within reference text.
- **Private Data Isolation:** The `.gitignore` file excludes `.env`, `chroma_db/`, `.venv/`, and temporary uploads to prevent accidental leaks.
- **Zero Hallucination Grounding:** Low temperature setting (`0.1`) and explicit negative constraints instruct Gemini to answer only what is supported by context, avoiding false deadlines, fees, or requirements.

---

## 🎓 College Assignment Note (Version 1)

This repository constitutes **Version 1 (Initial Release)** of the college assignment project:
- Establishing the core RAG architecture
- Local vector database persistence with ChromaDB
- Local multilingual embeddings with Sentence Transformers
- Grounded Gemini LLM answering
- Streamlit interactive interface with English & Malayalam support

*Later iterative enhancements (such as multi-modal document scanning, advanced hybrid re-ranking, and audio accessibility) will be developed in subsequent milestone iterations.*
