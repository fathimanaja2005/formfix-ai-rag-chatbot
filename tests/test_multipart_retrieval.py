"""
Multi-Part Query Decomposition, Hybrid Retrieval, and Partial Grounded Answering Tests.
Verifies the official Kerala e-District FAQ bug fix:
1. Combined query + both independent subquestions retrieve exact FAQ sections (Create Account, One Time Registration, 100KB/10 pages/1MB PDF limits).
2. Clean ingestion removes HTML/footer template noise.
3. Multi-part queries with one supported part and one missing part answer the supported portion and clearly disclose what is missing without fabricating citations.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ingest import get_embedding_model, DEFAULT_PERSIST_DIR
from official_ingest import (
    OFFICIAL_SOURCES_DIR,
    _chunk_official_source_payload,
    bootstrap_official_index_if_needed,
)
from rag import FormFixRAG, split_query_into_subquestions, is_malayalam_text


@pytest.fixture(scope="module")
def official_rag():
    embed = get_embedding_model()
    bootstrap_official_index_if_needed(
        persist_dir=DEFAULT_PERSIST_DIR,
        embedding_model=embed,
    )
    return FormFixRAG(
        persist_dir=DEFAULT_PERSIST_DIR,
        knowledge_mode="official",
        embedding_model=embed,
    )


class TestMultiPartAndHybridRetrieval:
    """Validates clean FAQ chunking, query splitting, hybrid search, and partial answers."""

    def test_edistrict_faq_clean_chunking_excludes_html_noise(self):
        faq_path = Path(OFFICIAL_SOURCES_DIR) / "kerala_edistrict_faq.json"
        payload = json.loads(faq_path.read_text(encoding="utf-8"))
        chunks = _chunk_official_source_payload(payload)
        assert len(chunks) >= 20
        joined = "\n".join(c.page_content for c in chunks)
        assert "3 wolf moon" not in joined.lower()
        assert "<img" not in joined.lower()
        assert "One Time Registration" in joined
        assert "100KB" in joined
        assert "1MB" in joined

    def test_query_splitter_propagates_portal_context(self):
        q = "How do I register and apply for a certificate on Kerala e-District, and what are the PDF upload size limits?"
        parts = split_query_into_subquestions(q)
        assert len(parts) == 2
        assert "register" in parts[0].lower()
        assert "pdf upload size limits" in parts[1].lower()
        assert "kerala e-district" in parts[1].lower()

        single = "How can Indian citizens search for eligible Central and State government schemes on myScheme?"
        assert split_query_into_subquestions(single) == [single]

    def test_subquestion_1_register_and_apply_certificate(self, official_rag):
        q = "How do I register and apply for a certificate on Kerala e-District?"
        docs = official_rag.retrieve_context(q, k=5, score_threshold=0.20)
        combined_text = "\n".join(d.page_content for d in docs)
        assert "Create Account" in combined_text
        assert "One Time Registration" in combined_text
        assert "Apply for a Certificate" in combined_text or "Apply for a certificate" in combined_text

        if not official_rag.api_key:
            pytest.skip("GEMINI_API_KEY not configured")
        res = official_rag.ask(q, k=5)
        low = res["answer"].lower()
        assert res["context_found"] is True
        assert "create account" in low
        assert "one time registration" in low
        assert "edistrict.kerala.gov.in" in low
        assert len(res["citations"]) > 0

    def test_subquestion_2_pdf_upload_limits(self, official_rag):
        q = "What are the PDF upload size limits on Kerala e-District?"
        docs = official_rag.retrieve_context(q, k=5, score_threshold=0.20)
        combined_text = "\n".join(d.page_content for d in docs)
        assert "100KB" in combined_text
        assert "1MB" in combined_text

        if not official_rag.api_key:
            pytest.skip("GEMINI_API_KEY not configured")
        res = official_rag.ask(q, k=5)
        low = res["answer"].lower()
        assert res["context_found"] is True
        assert "100kb" in low or "100 kb" in low
        assert "10" in low
        assert "1mb" in low or "1 mb" in low
        assert len(res["citations"]) > 0

    def test_combined_edistrict_multipart_query(self, official_rag):
        q = "How do I register and apply for a certificate on Kerala e-District, and what are the PDF upload size limits?"
        docs = official_rag.retrieve_context(q, k=5, score_threshold=0.20)
        combined_text = "\n".join(d.page_content for d in docs)
        assert "Create Account" in combined_text
        assert "One Time Registration" in combined_text
        assert "100KB" in combined_text
        assert "1MB" in combined_text

        if not official_rag.api_key:
            pytest.skip("GEMINI_API_KEY not configured")
        res = official_rag.ask(q, k=5)
        low = res["answer"].lower()
        assert res["context_found"] is True
        assert "create account" in low
        assert "one time registration" in low
        assert ("100kb" in low or "100 kb" in low)
        assert ("1mb" in low or "1 mb" in low)
        assert "edistrict.kerala.gov.in" in low
        assert len(res["citations"]) > 0

    def test_partial_support_answers_verified_part_only(self, official_rag):
        if not official_rag.api_key:
            pytest.skip("GEMINI_API_KEY not configured")
        q = "How do I create an account on Kerala e-District, and what is the fee for a 60-page Tatkaal Indian Passport?"
        res = official_rag.ask(q, k=5)
        low = res["answer"].lower()
        assert res["context_found"] is True
        assert "create account" in low
        assert "passportindia.gov.in" in low or "not available" in low or "not found" in low

    def test_malayalam_edistrict_multipart_retrieval(self, official_rag):
        q = "കേരള ഇ-ഡിസ്ട്രിക്റ്റിൽ അക്കൗണ്ട് തുടങ്ങുന്നതും സർട്ടിഫിക്കറ്റിന് അപേക്ഷിക്കുന്നതും എങ്ങനെയാണ്? PDF ഫയൽ സൈസ് പരിധി എത്രയാണ്?"
        docs = official_rag.retrieve_context(q, k=5, score_threshold=0.20)
        combined_text = "\n".join(d.page_content for d in docs)
        assert "One Time Registration" in combined_text or "Create Account" in combined_text
        assert "100KB" in combined_text

        if not official_rag.api_key:
            pytest.skip("GEMINI_API_KEY not configured")
        res = official_rag.ask(q, k=5, user_lang="ml")
        assert is_malayalam_text(res["answer"])
        assert "100" in res["answer"]
        assert len(res["citations"]) > 0
