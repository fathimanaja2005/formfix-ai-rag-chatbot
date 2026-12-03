"""
FormFix AI — Document Ingestion and Vector Indexing Module
Handles loading TXT, PDF, and DOCX documents, chunking, and embedding into ChromaDB.
"""

import os
import re
import glob
import time
import logging
import hashlib
import tempfile
import threading
from contextlib import contextmanager
from typing import List, Optional, Dict
from pathlib import Path
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
)
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_persist_dir(persist_dir: Optional[str] = None) -> str:
    """
    Returns a canonical absolute path for ChromaDB persistence.
    Falls back to system temp directory if the default repo directory is not writable.
    """
    raw = persist_dir if persist_dir else os.getenv("CHROMA_PERSIST_DIR")
    if raw:
        return str(Path(raw).expanduser().resolve())
    default_path = (PROJECT_ROOT / "chroma_db").resolve()
    try:
        default_path.mkdir(parents=True, exist_ok=True)
        return str(default_path)
    except OSError:
        temp_fallback = (Path(tempfile.gettempdir()) / "formfix_chroma_db").resolve()
        temp_fallback.mkdir(parents=True, exist_ok=True)
        return str(temp_fallback)


def resolve_kb_dir(kb_dir: Optional[str] = None) -> str:
    """Returns a canonical absolute path for the local knowledge base directory."""
    raw = kb_dir if kb_dir else os.getenv("KNOWLEDGE_BASE_DIR")
    if raw:
        return str(Path(raw).expanduser().resolve())
    return str((PROJECT_ROOT / "knowledge_base").resolve())


DEFAULT_PERSIST_DIR = resolve_persist_dir()
DEFAULT_KB_DIR = resolve_kb_dir()
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME",
    "formfix_government_docs_multilingual",
)

_LOCK_REGISTRY_GUARD = threading.Lock()
_COLLECTION_LOCKS: Dict[tuple, threading.RLock] = {}
_COLLECTION_LOCK_DEPTH: Dict[tuple, int] = {}


def _get_thread_lock(key: tuple) -> threading.RLock:
    with _LOCK_REGISTRY_GUARD:
        lock = _COLLECTION_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _COLLECTION_LOCKS[key] = lock
            _COLLECTION_LOCK_DEPTH[key] = 0
        return lock


@contextmanager
def chroma_collection_lock(
    persist_dir: Optional[str] = None,
    collection_name: str = COLLECTION_NAME,
    timeout: float = 120.0,
    stale_seconds: float = 180.0,
):
    """
    Re-entrant thread + cross-process file lock protecting a (persist_dir, collection_name) pair
    against concurrent Chroma collection deletion/creation/upsert races.
    """
    canonical_dir = resolve_persist_dir(persist_dir)
    Path(canonical_dir).mkdir(parents=True, exist_ok=True)
    key = (canonical_dir, collection_name)
    tlock = _get_thread_lock(key)

    lock_dir = Path(canonical_dir) / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", collection_name)
    lock_file = lock_dir / f"{safe_name}.lock"

    tlock.acquire()
    depth = _COLLECTION_LOCK_DEPTH.get(key, 0)
    fd = None
    try:
        if depth == 0:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                    os.write(fd, f"{os.getpid()}:{threading.get_ident()}".encode("ascii", errors="ignore"))
                    break
                except FileExistsError:
                    try:
                        age = time.time() - lock_file.stat().st_mtime
                        if age > stale_seconds:
                            lock_file.unlink(missing_ok=True)
                            continue
                    except OSError:
                        pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out waiting for Chroma lock on '{collection_name}' at '{canonical_dir}'"
                        )
                    time.sleep(0.05)
        _COLLECTION_LOCK_DEPTH[key] = depth + 1
        yield canonical_dir
    finally:
        new_depth = max(0, _COLLECTION_LOCK_DEPTH.get(key, 1) - 1)
        _COLLECTION_LOCK_DEPTH[key] = new_depth
        if new_depth == 0 and fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                lock_file.unlink(missing_ok=True)
            except OSError:
                pass
        tlock.release()


def reset_chroma_client_cache() -> None:
    """Clears Chroma's internal SharedSystemClient cache cleanly during stale-handle recovery."""
    try:
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:
        pass


def get_persistent_chroma_client(persist_dir: Optional[str] = None):
    """Returns a Chroma PersistentClient bound to the canonical absolute persist_dir."""
    import chromadb

    canonical_dir = resolve_persist_dir(persist_dir)
    Path(canonical_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=canonical_dir)


def get_embedding_model_name(embedding_model=None) -> str:
    """Returns the canonical name of the active embedding model."""
    if embedding_model is None:
        return (os.getenv("EMBEDDING_MODEL_NAME") or DEFAULT_EMBEDDING_MODEL).strip()
    return str(
        getattr(embedding_model, "model_name", None)
        or os.getenv("EMBEDDING_MODEL_NAME")
        or DEFAULT_EMBEDDING_MODEL
    ).strip()


class MultilingualSentenceTransformerWrapper:
    """
    Direct SentenceTransformer wrapper for cross-lingual multilingual embeddings.
    Supports English, Malayalam, Hindi, and 50+ languages with normalized cosine vectors.
    """

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading SentenceTransformer embedding model: {model_name}")
        try:
            self.model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(model_name, device="cpu")
        self.model_name = model_name

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return embs.tolist() if hasattr(embs, "tolist") else [list(e) for e in embs]

    def embed_query(self, text: str) -> List[float]:
        emb = self.model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        return emb.tolist() if hasattr(emb, "tolist") else list(emb)

    def __call__(self, input):
        if isinstance(input, str):
            return self.embed_query(input)
        return self.embed_documents(input)


def get_embedding_model(model_name: Optional[str] = None):
    """
    Initializes and returns an embedding function.
    Defaults to sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
    for robust cross-lingual English and Malayalam retrieval.
    Preserves local ONNX all-MiniLM-L6-v2 for legacy single-language collections.
    """
    model_name = (
        model_name
        or os.getenv("EMBEDDING_MODEL_NAME")
        or DEFAULT_EMBEDDING_MODEL
    ).strip()
    logger.info(f"Initializing embedding model: {model_name}")

    # 1. If explicitly requesting all-MiniLM-L6-v2 or chroma_onnx, use ONNX default
    if model_name in ("all-MiniLM-L6-v2", "chroma_onnx"):
        try:
            from chromadb.utils import embedding_functions

            class ChromaDefaultWrapper:
                def __init__(self):
                    self.ef = embedding_functions.DefaultEmbeddingFunction()
                    self.model_name = "all-MiniLM-L6-v2"

                def embed_documents(self, texts: List[str]) -> List[List[float]]:
                    return self.ef(texts)

                def embed_query(self, text: str) -> List[float]:
                    return self.ef([text])[0]

                def __call__(self, input):
                    if isinstance(input, str):
                        return self.embed_query(input)
                    return self.embed_documents(input)

            logger.info("Using local ONNX all-MiniLM-L6-v2 SentenceTransformer embedding function.")
            return ChromaDefaultWrapper()
        except Exception as e:
            logger.warning(f"Chroma default embedding function failed ({e}). Falling back to SentenceTransformer...")

    # 2. Multilingual SentenceTransformer (recommended and default)
    try:
        return MultilingualSentenceTransformerWrapper(model_name=model_name)
    except Exception as st_err:
        logger.warning(f"Native SentenceTransformer wrapper failed ({st_err}). Trying HuggingFaceEmbeddings...")

    # 3. Fallback to HuggingFaceEmbeddings
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings

        model_kwargs = {"device": "cpu"}
        encode_kwargs = {"normalize_embeddings": True}
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
        )
    except Exception as e:
        logger.warning(f"HuggingFaceEmbeddings failed ({e}). Falling back to Chroma's native ONNX embedding.")

    # 4. Fallback to Chroma native ONNX embedding
    from chromadb.utils import embedding_functions

    class ChromaDefaultWrapper:
        def __init__(self):
            self.ef = embedding_functions.DefaultEmbeddingFunction()
            self.model_name = "all-MiniLM-L6-v2"

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            return self.ef(texts)

        def embed_query(self, text: str) -> List[float]:
            return self.ef([text])[0]

        def __call__(self, input):
            if isinstance(input, str):
                return self.embed_query(input)
            return self.embed_documents(input)

    return ChromaDefaultWrapper()


def load_single_document(file_path: str) -> List[Document]:
    """
    Loads a document file according to its extension: .txt, .pdf, or .docx.
    Treats document contents strictly as passive text data.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = path.suffix.lower()
    docs: List[Document] = []

    try:
        if ext == ".txt":
            # Attempt utf-8 with fallback to latin-1
            try:
                loader = TextLoader(str(path), encoding="utf-8")
                docs = loader.load()
            except UnicodeDecodeError:
                loader = TextLoader(str(path), encoding="latin-1")
                docs = loader.load()

        elif ext == ".pdf":
            loader = PyPDFLoader(str(path))
            docs = loader.load()

        elif ext == ".docx":
            # Use Docx2txtLoader or direct python-docx fallback
            try:
                loader = Docx2txtLoader(str(path))
                docs = loader.load()
            except Exception:
                import docx

                doc = docx.Document(str(path))
                full_text = "\n\n".join([p.text for p in doc.paragraphs if p.text.strip()])
                docs = [Document(page_content=full_text, metadata={"source": str(path)})]
        else:
            logger.warning(f"Unsupported file format skipped: {path.name}")
            return []

    except Exception as e:
        logger.error(f"Error loading {path.name}: {e}")
        return []

    # Standardize metadata across loaders
    cleaned_docs = []
    for idx, doc in enumerate(docs):
        meta = dict(doc.metadata or {})
        meta["file_name"] = path.name
        meta["source"] = path.name
        meta["file_type"] = ext
        meta["sub_page"] = meta.get("page", idx + 1)
        # Extract title from the first non-empty line of content if possible
        lines = [line.strip("# \t\r") for line in doc.page_content.splitlines() if line.strip()]
        meta["doc_title"] = lines[0] if lines else path.stem.replace("_", " ").title()
        cleaned_docs.append(Document(page_content=doc.page_content, metadata=meta))

    logger.info(f"Loaded {len(cleaned_docs)} section(s) from {path.name}")
    return cleaned_docs


def load_all_documents(directory: str = DEFAULT_KB_DIR, relevant_only: bool = True) -> List[Document]:
    """
    Recursively scans the directory and loads all .txt, .pdf, and .docx documents.
    If relevant_only is True, skips unrelated non-government files (while preserving them on disk).
    """
    kb_path = Path(directory)
    if not kb_path.exists():
        logger.warning(f"Knowledge base directory does not exist: {directory}")
        kb_path.mkdir(parents=True, exist_ok=True)
        return []

    supported_extensions = ["*.txt", "*.pdf", "*.docx"]
    all_files = []
    for ext in supported_extensions:
        all_files.extend(glob.glob(str(kb_path / ext)))
        all_files.extend(glob.glob(str(kb_path / "**" / ext), recursive=True))

    # Deduplicate paths
    unique_files = sorted(list(set(all_files)))
    logger.info(f"Found {len(unique_files)} document file(s) in {directory}")

    all_docs: List[Document] = []
    for file_path in unique_files:
        fn = Path(file_path).name
        if relevant_only and "Task_6_Student_Command_Center" in fn:
            logger.info(f"Skipping unrelated non-government file from embedding index: {fn}")
            continue
        docs = load_single_document(file_path)
        all_docs.extend(docs)

    logger.info(f"Total raw document pages/sections loaded: {len(all_docs)}")
    return all_docs


def extract_section_title(text: str) -> Optional[str]:
    """
    Extracts a human-readable section title or heading from text content.
    Identifies lines starting with markdown headings (e.g. '## 3. Required Document Checklist')
    or numbered section headers.
    """
    for line in text.splitlines():
        trimmed = line.strip()
        if trimmed.startswith("## "):
            return trimmed.lstrip("#").strip()
        if trimmed.startswith("# ") and not any(
            trimmed.upper().startswith(f"# {p}")
            for p in ["KERALA", "INDIAN", "DIGILOCKER", "GOVERNMENT", "FICTIONAL"]
        ):
            return trimmed.lstrip("#").strip()
        match = re.match(r"^(?:Section|Part|Step)\s+\d+[:\.\-]", trimmed, re.IGNORECASE)
        if match and len(trimmed) < 100:
            return trimmed
    return None


def split_documents(
    docs: List[Document],
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> List[Document]:
    """
    Splits documents into overlapping chunks suitable for semantic search.
    Preserves document title, section headings, and source metadata with assigned chunk indexes.
    Uses heading-aware separators to avoid splitting structural form sections.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n## ", "\n## ", "\n\n", "\n", " ", ""],
        length_function=len,
    )

    chunks = text_splitter.split_documents(docs)
    current_doc_source = None
    current_section = None

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        source = chunk.metadata.get("source", "")
        if source != current_doc_source:
            current_doc_source = source
            current_section = None

        sec = extract_section_title(chunk.page_content)
        if sec:
            current_section = sec

        if current_section:
            chunk.metadata["section_title"] = current_section

    logger.info(f"Split {len(docs)} documents into {len(chunks)} searchable chunks")
    return chunks


def get_or_create_vector_store(
    persist_dir: Optional[str] = None,
    embedding_model=None,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """
    Safely attaches to or creates a Chroma collection using the canonical persist path
    and consistent cosine metric without invalidating existing collection UUIDs.
    """
    canonical_dir = resolve_persist_dir(persist_dir)
    if embedding_model is None:
        embedding_model = get_embedding_model()
    client = get_persistent_chroma_client(canonical_dir)
    client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"},
        create_collection_if_not_exists=True,
    )


def build_vector_store(
    chunks: List[Document],
    persist_dir: Optional[str] = None,
    embedding_model=None,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """
    Builds and persists a Chroma vector database from document chunks using deterministic IDs
    and in-place lock-protected upsert so concurrent readers do not lose their collection handle.
    """
    canonical_dir = resolve_persist_dir(persist_dir)
    if embedding_model is None:
        embedding_model = get_embedding_model()

    with chroma_collection_lock(canonical_dir, collection_name):
        if not chunks:
            logger.warning("No chunks provided to build vector store.")
            return get_or_create_vector_store(
                persist_dir=canonical_dir,
                embedding_model=embedding_model,
                collection_name=collection_name,
            )

        client = get_persistent_chroma_client(canonical_dir)
        col = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        target_ids: List[str] = []
        seen_ids = set()
        for idx, c in enumerate(chunks):
            src = re.sub(r"[^a-zA-Z0-9._-]", "_", str(c.metadata.get("file_name") or c.metadata.get("source") or "doc"))
            cidx = c.metadata.get("chunk_index", idx)
            cid = f"{src}__chunk_{cidx}"
            if cid in seen_ids:
                cid = f"{src}__chunk_{cidx}_{idx}"
            seen_ids.add(cid)
            target_ids.append(cid)

        logger.info(f"Indexing {len(chunks)} chunks into ChromaDB at '{canonical_dir}' with cosine metric...")
        vector_store = Chroma(
            client=client,
            collection_name=collection_name,
            embedding_function=embedding_model,
            collection_metadata={"hnsw:space": "cosine"},
            create_collection_if_not_exists=True,
        )

        try:
            batch_size = 100
            for start in range(0, len(chunks), batch_size):
                vector_store.add_documents(
                    documents=chunks[start : start + batch_size],
                    ids=target_ids[start : start + batch_size],
                )
        except Exception as e:
            logger.warning(f"In-place upsert hit '{e}'; recreating '{collection_name}' under lock...")
            try:
                client.delete_collection(name=collection_name)
            except Exception:
                pass
            col = client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            vector_store = Chroma(
                client=client,
                collection_name=collection_name,
                embedding_function=embedding_model,
                collection_metadata={"hnsw:space": "cosine"},
                create_collection_if_not_exists=True,
            )
            for start in range(0, len(chunks), 100):
                vector_store.add_documents(
                    documents=chunks[start : start + 100],
                    ids=target_ids[start : start + 100],
                )

        # Prune stale IDs in-place if the source set shrank
        try:
            col = client.get_collection(name=collection_name)
            existing_ids = set((col.get(include=[]) or {}).get("ids") or [])
            stale_ids = list(existing_ids - set(target_ids))
            if stale_ids:
                col.delete(ids=stale_ids)
        except Exception as prune_err:
            logger.debug(f"Stale chunk cleanup skipped for '{collection_name}': {prune_err}")

        logger.info("ChromaDB vector store successfully created and persisted.")
        return vector_store


def get_existing_vector_store(
    persist_dir: Optional[str] = None,
    embedding_model=None,
    collection_name: str = COLLECTION_NAME,
    create_if_missing: bool = False,
) -> Optional[Chroma]:
    """
    Loads an existing persistent Chroma vector store if the target collection exists.
    Optionally creates it safely via get_or_create when create_if_missing=True.
    """
    canonical_dir = resolve_persist_dir(persist_dir)
    persist_path = Path(canonical_dir)
    if not create_if_missing and (not persist_path.exists() or not any(persist_path.iterdir())):
        return None

    client = get_persistent_chroma_client(canonical_dir)
    if not create_if_missing:
        try:
            client.get_collection(name=collection_name)
        except Exception:
            return None
    else:
        client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    if embedding_model is None:
        embedding_model = get_embedding_model()

    return Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"},
        create_collection_if_not_exists=create_if_missing,
    )


def reindex_knowledge_base(
    kb_dir: str = DEFAULT_KB_DIR,
    persist_dir: str = DEFAULT_PERSIST_DIR,
    embedding_model=None,
    collection_name: str = COLLECTION_NAME,
) -> tuple[int, int]:
    """
    Orchestrates the full reindexing pipeline.
    Returns (num_documents_loaded, num_chunks_created).
    """
    docs = load_all_documents(kb_dir, relevant_only=True)
    if not docs:
        logger.warning(f"No documents found to index in {kb_dir}")
        return 0, 0

    chunks = split_documents(docs)
    build_vector_store(
        chunks,
        persist_dir=persist_dir,
        embedding_model=embedding_model,
        collection_name=collection_name,
    )
    return len(docs), len(chunks)


if __name__ == "__main__":
    print("=" * 65)
    print(" FormFix AI — Knowledge Base Ingestion & Embedding Pipeline")
    print("=" * 65)
    docs_count, chunks_count = reindex_knowledge_base()
    print(f"\n[DONE] Ingestion Complete!")
    print(f"       Total Documents Processed : {docs_count}")
    print(f"       Total Chunks Generated   : {chunks_count}")
    print(f"       ChromaDB Persistence Dir : {DEFAULT_PERSIST_DIR}")
    print("=" * 65)
