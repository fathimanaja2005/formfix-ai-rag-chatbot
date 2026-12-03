"""
ChromaDB Lifecycle, Concurrency, and Ephemeral Cloud Recovery Tests for FormFix AI.
Verifies:
1. Fresh deployment bootstrap from bundled official_kb/sources/*.json
2. Repeated startup idempotency via manifest & deterministic chunk IDs
3. Missing collection & stale cached vector-store handle auto-recovery (no NotFoundError crash)
4. Concurrent initialization across multiple threads (simulating Streamlit Cloud sessions / health checks)
5. Canonical absolute persist path resolution and post-startup bilingual retrieval
"""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ingest import (
    get_embedding_model,
    get_persistent_chroma_client,
    resolve_persist_dir,
    DEFAULT_PERSIST_DIR,
)
from official_ingest import (
    OFFICIAL_COLLECTION_NAME,
    OFFICIAL_SOURCES_DIR,
    bootstrap_official_index_if_needed,
    rebuild_official_index_from_bundled_sources,
    _manifest_path,
)
from rag import FormFixRAG


@pytest.fixture(scope="module")
def shared_embedding():
    """Shared multilingual embedding model fixture."""
    return get_embedding_model()


class TestChromaResilienceAndCloudRecovery:
    """Tests ChromaDB startup, idempotency, missing-collection recovery, and concurrency."""

    def test_canonical_persist_dir_resolution(self):
        project_root = Path(__file__).resolve().parent.parent
        expected = str((project_root / "chroma_db").resolve())
        assert Path(DEFAULT_PERSIST_DIR).is_absolute()
        assert resolve_persist_dir(str(project_root / "chroma_db")) == expected
        assert resolve_persist_dir(expected) == expected

    def test_fresh_deployment_bootstrap_and_retrieval(self, tmp_path, shared_embedding):
        persist_dir = str(tmp_path / "ephemeral_chroma")
        source_files_before = sorted(p.name for p in Path(OFFICIAL_SOURCES_DIR).glob("*.json"))
        assert len(source_files_before) == 12, "Expected 12 bundled official source JSON files"

        ran = bootstrap_official_index_if_needed(
            persist_dir=persist_dir,
            embedding_model=shared_embedding,
            collection_name=OFFICIAL_COLLECTION_NAME,
        )
        assert ran is True

        # Source JSON files must remain completely untouched
        source_files_after = sorted(p.name for p in Path(OFFICIAL_SOURCES_DIR).glob("*.json"))
        assert source_files_after == source_files_before

        # Manifest and collection count check
        manifest_file = _manifest_path(persist_dir, OFFICIAL_COLLECTION_NAME)
        assert manifest_file.exists()
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        assert manifest["chunk_count"] > 0
        assert manifest["source_count"] == len(source_files_before)

        client = get_persistent_chroma_client(persist_dir)
        col = client.get_collection(name=OFFICIAL_COLLECTION_NAME)
        assert col.count() == manifest["chunk_count"]

        # Verify actual retrieval in English and Malayalam after fresh startup
        rag = FormFixRAG(
            persist_dir=persist_dir,
            knowledge_mode="official",
            embedding_model=shared_embedding,
        )
        en_docs = rag.retrieve_context("What is the fee for a Learner's Licence on Parivahan?", k=3)
        assert len(en_docs) > 0
        assert any("parivahan" in str(d.metadata.get("file_name", "")).lower() for d in en_docs)

        ml_docs = rag.retrieve_context("കേരള ഇ-ഡിസ്ട്രിക്റ്റിൽ അക്കൗണ്ട് എങ്ങനെ തുടങ്ങാം?", k=3)
        assert len(ml_docs) > 0
        assert any("edistrict" in str(d.metadata.get("file_name", "")).lower() for d in ml_docs)

    def test_repeated_startup_no_duplicate_rebuilds(self, tmp_path, shared_embedding):
        persist_dir = str(tmp_path / "repeat_chroma")

        first_ran = bootstrap_official_index_if_needed(
            persist_dir=persist_dir,
            embedding_model=shared_embedding,
            collection_name=OFFICIAL_COLLECTION_NAME,
        )
        assert first_ran is True

        client = get_persistent_chroma_client(persist_dir)
        col1 = client.get_collection(name=OFFICIAL_COLLECTION_NAME)
        uuid1 = str(col1.id)
        count1 = col1.count()

        # Deterministic IDs must not use random UUIDs
        sample_ids = (col1.get(limit=5, include=[]) or {}).get("ids") or []
        assert all("__chunk_" in sid for sid in sample_ids), f"Expected deterministic chunk IDs, got {sample_ids}"

        # Second & third startups must skip rebuild cleanly
        second_ran = bootstrap_official_index_if_needed(
            persist_dir=persist_dir,
            embedding_model=shared_embedding,
            collection_name=OFFICIAL_COLLECTION_NAME,
        )
        third_ran = bootstrap_official_index_if_needed(
            persist_dir=persist_dir,
            embedding_model=shared_embedding,
            collection_name=OFFICIAL_COLLECTION_NAME,
        )
        assert second_ran is False
        assert third_ran is False

        # Forced in-place rebuild must preserve the existing collection UUID and avoid duplicates
        _, rebuilt_count = rebuild_official_index_from_bundled_sources(
            persist_dir=persist_dir,
            embedding_model=shared_embedding,
            collection_name=OFFICIAL_COLLECTION_NAME,
            force_rebuild=True,
        )
        col2 = client.get_collection(name=OFFICIAL_COLLECTION_NAME)
        assert str(col2.id) == uuid1, "In-place rebuild should preserve collection UUID"
        assert col2.count() == count1 == rebuilt_count

    def test_missing_collection_and_stale_handle_recovery(self, tmp_path, shared_embedding):
        persist_dir = str(tmp_path / "stale_chroma")

        bootstrap_official_index_if_needed(
            persist_dir=persist_dir,
            embedding_model=shared_embedding,
            collection_name=OFFICIAL_COLLECTION_NAME,
        )
        rag = FormFixRAG(
            persist_dir=persist_dir,
            knowledge_mode="official",
            embedding_model=shared_embedding,
        )
        assert rag.is_collection_ready() is True

        # Externally delete collection so rag._vector_store holds a deleted collection UUID
        client = get_persistent_chroma_client(persist_dir)
        client.delete_collection(name=OFFICIAL_COLLECTION_NAME)
        assert rag.is_collection_ready() is False

        # Retrieval must self-heal without crashing with NotFoundError
        recovered_docs = rag.retrieve_context("What is the PDF upload size limit on Kerala e-District?", k=3)
        assert len(recovered_docs) > 0
        assert rag.is_collection_ready() is True
        assert any("edistrict" in str(d.metadata.get("file_name", "")).lower() for d in recovered_docs)

    def test_concurrent_bootstrap_and_retrieval(self, tmp_path, shared_embedding):
        persist_dir = str(tmp_path / "concurrent_chroma")
        num_workers = 6
        barrier = threading.Barrier(num_workers)
        bootstrap_flags = []
        retrieval_counts = []
        errors = []
        result_lock = threading.Lock()

        def worker(idx: int):
            try:
                barrier.wait(timeout=15)
                did_run = bootstrap_official_index_if_needed(
                    persist_dir=persist_dir,
                    embedding_model=shared_embedding,
                    collection_name=OFFICIAL_COLLECTION_NAME,
                )
                engine = FormFixRAG(
                    persist_dir=persist_dir,
                    knowledge_mode="official",
                    embedding_model=shared_embedding,
                )
                docs = engine.retrieve_context("Driving Licence renewal Form 2 30 days grace period", k=3)
                with result_lock:
                    bootstrap_flags.append(did_run)
                    retrieval_counts.append(len(docs))
            except Exception as exc:
                with result_lock:
                    errors.append(f"worker-{idx}: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)

        assert not errors, f"Concurrent initialization errors occurred: {errors}"
        assert sum(1 for flag in bootstrap_flags if flag) == 1, (
            f"Expected exactly 1 concurrent bootstrap rebuild, got {bootstrap_flags}"
        )
        assert all(cnt > 0 for cnt in retrieval_counts), f"Expected all workers to retrieve chunks, got {retrieval_counts}"

    def test_multiprocess_concurrent_bootstrap(self, tmp_path):
        persist_dir = str(tmp_path / "multiproc_chroma")
        project_root = str(Path(__file__).resolve().parent.parent)
        worker_code = (
            "import json, sys\n"
            "from official_ingest import bootstrap_official_index_if_needed, OFFICIAL_COLLECTION_NAME\n"
            "from rag import FormFixRAG\n"
            "pdir = sys.argv[1]\n"
            "ran = bootstrap_official_index_if_needed(persist_dir=pdir, collection_name=OFFICIAL_COLLECTION_NAME)\n"
            "rag = FormFixRAG(persist_dir=pdir, knowledge_mode='official')\n"
            "docs = rag.retrieve_context('Learner Licence fee Form 3', k=2)\n"
            "print(json.dumps({'ran': ran, 'docs': len(docs)}))\n"
        )

        env = os.environ.copy()
        env["CHROMA_PERSIST_DIR"] = persist_dir
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", worker_code, persist_dir],
                cwd=project_root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(3)
        ]

        outputs = []
        for idx, proc in enumerate(procs):
            out, err = proc.communicate(timeout=180)
            assert proc.returncode == 0, f"Subprocess {idx} failed (rc={proc.returncode}): {err}"
            last_line = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("{")][-1]
            outputs.append(json.loads(last_line))

        assert sum(1 for item in outputs if item["ran"]) == 1, (
            f"Expected exactly 1 subprocess to build index, got {outputs}"
        )
        assert all(item["docs"] > 0 for item in outputs)

    def test_streamlit_app_startup_and_rerun(self, tmp_path, monkeypatch):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        persist_dir = str((tmp_path / "apptest_chroma").resolve())
        monkeypatch.setenv("CHROMA_PERSIST_DIR", persist_dir)
        st.cache_resource.clear()

        project_root = Path(__file__).resolve().parent.parent
        app_path = str(project_root / "app.py")

        at = AppTest.from_file(app_path, default_timeout=120)
        at.run()
        assert not at.exception, f"AppTest raised exception on initial startup: {at.exception}"
        assert "rag_engine" in at.session_state
        engine = at.session_state["rag_engine"]
        assert engine.persist_dir == persist_dir
        assert engine.is_collection_ready() is True

        docs = engine.retrieve_context("What is the PDF upload size limit on Kerala e-District?", k=3)
        assert len(docs) > 0

        # Repeated rerun should succeed cleanly with zero errors
        at.run()
        assert not at.exception, f"AppTest raised exception on rerun: {at.exception}"
