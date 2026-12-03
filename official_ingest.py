"""
FormFix AI — Official Indian Government Knowledge Base Ingestion & Update Pipeline
Handles allowlisted official source registry validation, robots.txt compliance,
clean HTML/PDF/DOCX/TXT extraction, duplicate detection, version history,
incremental ChromaDB indexing, and Streamlit Cloud bootstrap from bundled sources.
"""

import os
import re
import json
import time
import hashlib
import logging
import urllib.robotparser
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from lxml import html as lxml_html
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from chromadb.errors import NotFoundError

from ingest import (
    DEFAULT_PERSIST_DIR,
    PROJECT_ROOT,
    resolve_persist_dir,
    chroma_collection_lock,
    get_persistent_chroma_client,
    reset_chroma_client_cache,
    get_embedding_model,
    get_embedding_model_name,
    extract_section_title,
    load_single_document,
)

logger = logging.getLogger(__name__)


def resolve_official_kb_dir(kb_dir: Optional[str] = None) -> str:
    """Returns a canonical absolute path for official_kb directory."""
    raw = kb_dir if kb_dir else os.getenv("OFFICIAL_KB_DIR")
    if raw:
        return str(Path(raw).expanduser().resolve())
    return str((PROJECT_ROOT / "official_kb").resolve())


OFFICIAL_KB_DIR = resolve_official_kb_dir()
OFFICIAL_SOURCES_DIR = str((Path(OFFICIAL_KB_DIR) / "sources").resolve())
OFFICIAL_MANUAL_DIR = str((Path(OFFICIAL_KB_DIR) / "manual_uploads").resolve())
REGISTRY_PATH = str((Path(OFFICIAL_KB_DIR) / "source_registry.json").resolve())
TAXONOMY_PATH = str((Path(OFFICIAL_KB_DIR) / "taxonomy.json").resolve())
CATALOG_PATH = str((Path(OFFICIAL_KB_DIR) / "services_catalog.json").resolve())

OFFICIAL_COLLECTION_NAME = os.getenv(
    "OFFICIAL_CHROMA_COLLECTION_NAME",
    "formfix_official_gov_docs",
)

USER_AGENT = "FormFixAI-CivicAssistant/1.0 (Respectful public-info indexer)"
REQUEST_DELAY_SECONDS = 0.6
STALE_THRESHOLD_DAYS = 90


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _today_date() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_taxonomy(path: str = TAXONOMY_PATH) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"categories": [], "supported_jurisdictions": {}}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_source_registry(path: str = REGISTRY_PATH) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"registry_version": "1.0.0", "approved_domains": [], "sources": []}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_source_registry(registry: Dict[str, Any], path: str = REGISTRY_PATH) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    registry["last_registry_update"] = _today_date()
    with open(p, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)


def is_url_allowlisted(url: str, registry: Optional[Dict[str, Any]] = None) -> bool:
    """Strictly validates HTTPS scheme and domain membership in the approved government allowlist."""
    if not url:
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme != "https" or not parsed.netloc:
        return False
    host = parsed.netloc.lower().split(":")[0]
    reg = registry or load_source_registry()
    approved = {d.lower() for d in reg.get("approved_domains", [])}
    return host in approved or any(host.endswith("." + d) for d in approved)


def check_robots_compliance(
    url: str,
    robots_cache: Optional[Dict[str, Tuple[bool, Optional[urllib.robotparser.RobotFileParser], str]]] = None,
    timeout: int = 10,
) -> Tuple[bool, str]:
    """
    Respects robots.txt before automated fetching.
    Never bypasses HTTP 403/401 or explicit Disallow rules.
    """
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    if robots_cache is not None and base in robots_cache:
        ok, rp, reason = robots_cache[base]
        if not ok:
            return False, reason
        if rp is not None and not rp.can_fetch("*", url):
            return False, "Disallowed by robots.txt"
        return True, reason

    robots_url = f"{base}/robots.txt"
    try:
        resp = requests.get(robots_url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if resp.status_code in (401, 403):
            if robots_cache is not None:
                robots_cache[base] = (False, None, f"robots.txt returned HTTP {resp.status_code}")
            return False, f"robots.txt returned HTTP {resp.status_code}"
        if resp.status_code == 200:
            rp = urllib.robotparser.RobotFileParser()
            rp.parse(resp.text.splitlines())
            allowed = rp.can_fetch("*", url)
            if robots_cache is not None:
                robots_cache[base] = (True, rp, "robots.txt parsed (200 OK)")
            return (allowed, "Allowed by robots.txt" if allowed else "Disallowed by robots.txt")
        # 404 on robots.txt means no crawl restrictions published
        if robots_cache is not None:
            robots_cache[base] = (True, None, f"No robots.txt (HTTP {resp.status_code})")
        return True, f"No robots.txt (HTTP {resp.status_code})"
    except Exception as e:
        reason = f"robots.txt check failed ({type(e).__name__}: {e})"
        if robots_cache is not None:
            robots_cache[base] = (False, None, reason)
        return False, reason


def extract_readable_html(raw_html: str, source_url: str = "") -> Tuple[str, str, Optional[str]]:
    """
    Extracts clean, structured text from HTML while removing navigation menus,
    headers, footers, scripts, styles, accessibility toolbars, and login modals.
    Returns (title, structured_markdown_text, optional_modified_date).
    """
    tree = lxml_html.fromstring(raw_html)

    # Extract title and optional meta modified date
    titles = tree.xpath("//title/text()")
    page_title = " ".join(titles[0].split()) if titles else "Official Government Service Page"

    modified_date = None
    for meta_xp in [
        "//meta[@property='article:modified_time']/@content",
        "//meta[@name='dcterms.modified']/@content",
        "//meta[@name='last-modified']/@content",
    ]:
        vals = tree.xpath(meta_xp)
        if vals and vals[0].strip():
            modified_date = vals[0].strip()[:10]
            break

    # Identify main content root BEFORE stripping outer layout wrappers
    # so body/wrapper classes like 'no-sidebars' never wipe out <main>.
    root = tree
    for main_xp in ["//main", "//article", "//*[@id='block-system-main']", "//body"]:
        candidates = tree.xpath(main_xp)
        if candidates:
            txt_test = " ".join(" ".join(candidates[0].xpath(".//text()")).split())
            if len(txt_test) > 200:
                root = candidates[0]
                break

    # Remove non-content / navigation clutter strictly inside the selected root
    drop_xpaths = [
        ".//script",
        ".//style",
        ".//noscript",
        ".//svg",
        ".//nav",
        ".//header",
        ".//footer",
        ".//aside",
        ".//*[contains(concat(' ', normalize-space(@class), ' '), ' sidebar ')]",
        ".//*[contains(concat(' ', normalize-space(@class), ' '), ' breadcrumb ')]",
        ".//*[contains(@id, 'accessibility')]",
        ".//*[contains(concat(' ', normalize-space(@class), ' '), ' modal ')]",
        ".//*[contains(@id, 'login-modal') or @id='login']",
    ]
    for xp in drop_xpaths:
        for el in root.xpath(xp):
            if el is root:
                continue
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)

    lines: List[str] = []
    block_tags = {"h1", "h2", "h3", "h4", "p", "li", "tr", "dt", "dd", "div", "section"}

    def _walk(node):
        if not isinstance(node.tag, str):
            return
        tag = node.tag.lower()
        if tag in ("h1", "h2", "h3", "h4"):
            heading = " ".join(" ".join(node.xpath(".//text()")).split())
            if heading:
                prefix = "#" if tag == "h1" else "##" if tag == "h2" else "###"
                lines.append(f"\n{prefix} {heading}\n")
            return
        if tag == "li":
            item = " ".join(" ".join(node.xpath(".//text()")).split())
            if item:
                lines.append(f"- {item}")
            return
        if tag == "tr":
            cells = [" ".join(" ".join(td.xpath(".//text()")).split()) for td in node.xpath("./th|./td")]
            cells = [c for c in cells if c]
            if cells:
                lines.append(" | ".join(cells))
            return
        if tag == "p":
            para = " ".join(" ".join(node.xpath(".//text()")).split())
            if para:
                lines.append(para + "\n")
            return

        if node.text and node.text.strip():
            lines.append(" ".join(node.text.split()))
        for child in node:
            _walk(child)
            if child.tail and child.tail.strip():
                lines.append(" ".join(child.tail.split()))
        if tag in block_tags:
            lines.append("")

    _walk(root)
    cleaned = "\n".join(lines)
    # Collapse excessive blank lines and filter residual portal chrome lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    noise_phrases = [
        "Accessibility Menu",
        "Keyboard Nav",
        "Skip to main content",
        "Back to Home.",
    ]
    filtered_lines = [
        ln for ln in cleaned.splitlines()
        if ln.strip() not in noise_phrases
    ]
    final_text = "\n".join(filtered_lines).strip()
    return page_title, final_text, modified_date


def _detect_access_block(text: str, raw_html: str = "") -> Optional[str]:
    low_html = raw_html.lower()
    if "<noscript>" in low_html and len(text) < 400:
        return "spa_requires_manual_export"
    if len(text.strip()) < 150:
        return "empty_or_js_rendered"
    if "access denied" in text.lower()[:400] and len(text) < 1000:
        return "blocked_robots_or_403"
    return None


def fetch_official_source(
    entry: Dict[str, Any],
    robots_cache: Optional[Dict[str, Tuple[bool, Optional[urllib.robotparser.RobotFileParser], str]]] = None,
    edistrict_session_tokens: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Fetches a single allowlisted official source cleanly respecting robots.txt and rate limits.
    Returns a result dict with status, content, title, modified_date, and error details.
    """
    url = entry["source_url"]
    if not is_url_allowlisted(url):
        return {"ok": False, "status": "rejected_non_allowlisted", "error": f"URL not in official allowlist: {url}"}

    if not entry.get("allow_automated_fetch", False):
        return {
            "ok": False,
            "status": entry.get("verification_status", "manual_upload_required"),
            "error": entry.get("notes", "Automated fetching disabled; manual upload required."),
        }

    allowed, robots_reason = check_robots_compliance(url, robots_cache=robots_cache)
    if not allowed:
        return {"ok": False, "status": "blocked_robots_or_403", "error": robots_reason}

    headers = {"User-Agent": USER_AGENT}
    fetch_mode = entry.get("fetch_mode", "html")

    try:
        if fetch_mode == "edistrict_session_html":
            if edistrict_session_tokens is None:
                edistrict_session_tokens = {}
            if "session" not in edistrict_session_tokens:
                sess = requests.Session()
                r0 = sess.get("https://edistrict.kerala.gov.in/", headers=headers, timeout=15)
                if r0.status_code != 200:
                    return {
                        "ok": False,
                        "status": f"http_{r0.status_code}_temporary_unavailable",
                        "error": f"eDistrict home returned HTTP {r0.status_code}",
                    }
                edistrict_session_tokens["session"] = sess
                edistrict_session_tokens["home_html"] = r0.text
                time.sleep(REQUEST_DELAY_SECONDS)
            sess = edistrict_session_tokens["session"]
            home_html = edistrict_session_tokens["home_html"]
            event = urlparse(url).query.replace("event=", "").split("&")[0]
            m = re.search(rf"generalService\.htm\?event={re.escape(event)}&token=[A-Za-z0-9]+", home_html)
            if not m:
                return {"ok": False, "status": "manual_review_required", "error": f"Session link for event={event} not found on eDistrict home."}
            target_url = "https://edistrict.kerala.gov.in/" + m.group(0)
            resp = sess.get(target_url, headers=headers, timeout=15)
        else:
            resp = requests.get(url, headers=headers, timeout=15, allow_redirects=True)

        time.sleep(REQUEST_DELAY_SECONDS)

        if resp.status_code in (401, 403):
            return {"ok": False, "status": "blocked_robots_or_403", "error": f"HTTP {resp.status_code}"}
        if resp.status_code >= 400:
            return {"ok": False, "status": "http_error", "error": f"HTTP {resp.status_code}"}

        ct = (resp.headers.get("Content-Type") or "").lower()
        last_mod_hdr = resp.headers.get("Last-Modified")

        if "pdf" in ct or url.lower().endswith(".pdf"):
            import io
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(resp.content))
            pages_text = []
            for idx, page in enumerate(reader.pages):
                pt = (page.extract_text() or "").strip()
                if pt:
                    pages_text.append((idx, pt))
            total_len = sum(len(t) for _, t in pages_text)
            if total_len < 100:
                return {"ok": False, "status": "scanned_pdf_manual_review", "error": "PDF has insufficient selectable text (likely scanned image)."}
            combined = "\n\n".join(f"[Page {i + 1}]\n{t}" for i, t in pages_text)
            return {
                "ok": True,
                "status": "verified",
                "title": entry["service_name"],
                "content": combined,
                "pages": pages_text,
                "source_updated_at": last_mod_hdr or "Not specified",
            }

        title, clean_text, meta_modified = extract_readable_html(resp.text, source_url=url)
        block_reason = _detect_access_block(clean_text, resp.text)
        if block_reason:
            return {"ok": False, "status": block_reason, "error": f"Extracted text blocked or too short ({len(clean_text)} chars)."}

        return {
            "ok": True,
            "status": "verified",
            "title": title,
            "content": clean_text,
            "source_updated_at": meta_modified or last_mod_hdr or "Not specified in source HTML",
        }
    except requests.Timeout:
        return {"ok": False, "status": "timeout_unreachable", "error": "Request timed out"}
    except Exception as e:
        return {"ok": False, "status": "fetch_error", "error": f"{type(e).__name__}: {e}"}


def save_bundled_source(entry: Dict[str, Any], content: str, doc_title: str, pages: Optional[List[Tuple[int, str]]] = None) -> str:
    """Saves verified source content and metadata into official_kb/sources/<source_id>.json for Streamlit Cloud portability."""
    Path(OFFICIAL_SOURCES_DIR).mkdir(parents=True, exist_ok=True)
    out_path = Path(OFFICIAL_SOURCES_DIR) / f"{entry['source_id']}.json"
    payload = {
        "metadata": {
            "source_id": entry["source_id"],
            "service_name": entry["service_name"],
            "category_id": entry["category_id"],
            "department": entry["department"],
            "jurisdiction": entry["jurisdiction"],
            "source_url": entry["source_url"],
            "portal_url": entry["portal_url"],
            "doc_title": doc_title,
            "file_name": f"{entry['source_id']}.json",
            "verification_status": entry.get("verification_status", "verified"),
            "last_verified_date": entry.get("last_verified_at", _today_date())[:10] if entry.get("last_verified_at") else _today_date(),
            "source_updated_at": entry.get("source_updated_at") or "Not specified",
            "version": entry.get("version", 1),
            "content_hash": entry.get("content_hash"),
            "source_type": "official",
        },
        "content": content,
    }
    if pages is not None:
        payload["pages"] = [{"page": p, "text": t} for p, t in pages]

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return str(out_path)


def _clean_official_text_for_indexing(text: str) -> str:
    """
    Removes residual HTML/comment template leakage (e.g. raw tags, demo placeholders)
    and trailing portal footer chrome, and promotes structured FAQ items onto clean
    markdown headings so Q&A items are not buried inside unrelated sections.
    """
    if not text:
        return ""

    # Strip commented-out or literal HTML blocks containing Bootstrap demo filler
    cleaned = re.sub(
        r'<div\b[^>]*class="container-fluid"[^>]*>.*?TERMS AND CONDITIONS',
        "TERMS AND CONDITIONS",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    # Remove standalone residual HTML tags such as <img ...> or <a ...>
    cleaned = re.sub(r"<(?:img|a|div|span|ul|li|h\d)\b[^>]*>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"</(?:a|div|span|ul|li|h\d)>", "", cleaned, flags=re.IGNORECASE)

    # Trim trailing generic portal footer boilerplate
    footer_markers = [
        "\nGovernment Websites\n",
        "\nWebSite Policies\n",
        "\nTERMS AND CONDITIONS\n",
    ]
    for marker in footer_markers:
        idx = cleaned.find(marker)
        if idx > 120:
            cleaned = cleaned[:idx]

    # Clean repeated spaced-out banner title while keeping semantic keywords
    cleaned = cleaned.replace("e D i s t r i c t Kerala", "Kerala e-District (eDistrict)")

    # Promote FAQ items ("Question one\n- ..." / "Question 15\n- ...") to clean headings
    cleaned = re.sub(
        r"(?:(?<=^)|(?<=\n)|(?<= ))(Question\s+(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|\d+))\s*(?:\n\s*-\s*|\s*-\s*)",
        r"\n\n## \1: ",
        cleaned,
    )
    # Also split inline FAQ Question boundaries inside a line (e.g. "...not allowed Question nine - ...")
    cleaned = re.sub(
        r"(?<!\n)\s+(## Question\s+(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|\d+): )",
        r"\n\n\1",
        cleaned,
    )
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _chunk_official_source_payload(payload: Dict[str, Any], chunk_size: int = 750, chunk_overlap: int = 120) -> List[Document]:
    """Splits a verified official source payload into deduplicated, richly annotated LangChain Documents."""
    meta_base = dict(payload["metadata"])
    meta_base["source"] = meta_base.get("source_url", meta_base.get("file_name", "official"))

    raw_docs: List[Document] = []
    if "pages" in payload and payload["pages"]:
        for p in payload["pages"]:
            m = dict(meta_base)
            m["page"] = p["page"]
            m["file_type"] = ".pdf"
            raw_docs.append(Document(page_content=_clean_official_text_for_indexing(p["text"]), metadata=m))
    else:
        m = dict(meta_base)
        m["file_type"] = ".html"
        raw_docs.append(Document(page_content=_clean_official_text_for_indexing(payload["content"]), metadata=m))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n- ", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(raw_docs)

    seen_hashes = set()
    unique_chunks: List[Document] = []
    current_section = meta_base.get("service_name")

    for i, c in enumerate(chunks):
        text = c.page_content.strip()
        if len(text) < 40:
            continue
        norm = re.sub(r"\s+", " ", text).lower()
        chash = compute_sha256(norm)
        if chash in seen_hashes:
            continue
        seen_hashes.add(chash)

        sec = extract_section_title(text)
        if sec:
            current_section = sec
        sec_clean = (current_section or meta_base.get("service_name") or "Reference Section").strip()
        if len(sec_clean) > 110:
            q_end = sec_clean.find("?")
            if 10 < q_end <= 110:
                sec_clean = sec_clean[: q_end + 1]
            else:
                sec_clean = sec_clean[:107].rstrip() + "..."
        c.metadata["section_title"] = sec_clean
        c.metadata["chunk_index"] = len(unique_chunks)
        c.metadata["chunk_hash"] = chash
        unique_chunks.append(c)

    return unique_chunks


def _manifest_path(persist_dir: str, collection_name: str) -> Path:
    canonical_dir = resolve_persist_dir(persist_dir)
    safe_col = re.sub(r"[^a-zA-Z0-9._-]", "_", collection_name)
    return Path(canonical_dir) / f".formfix_manifest_{safe_col}.json"


def _read_manifest(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_manifest_atomic(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f".tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def compute_bundled_sources_fingerprint(
    sources_dir: Optional[str] = None,
    embedding_model=None,
    collection_name: str = OFFICIAL_COLLECTION_NAME,
) -> Tuple[str, List[Path], List[Dict[str, str]]]:
    """Computes a deterministic content-version hash over all bundled official source JSONs."""
    sdir = Path(sources_dir).expanduser().resolve() if sources_dir else Path(OFFICIAL_SOURCES_DIR)
    if not sdir.exists():
        return "", [], []

    json_files = sorted(sdir.glob("*.json"))
    files_meta: List[Dict[str, str]] = []
    for jf in json_files:
        file_bytes = jf.read_bytes()
        fhash = hashlib.sha256(file_bytes).hexdigest()
        files_meta.append({"file": jf.name, "sha256": fhash})

    model_name = get_embedding_model_name(embedding_model)
    canonical = json.dumps(
        {
            "schema_version": 3,
            "collection_name": collection_name,
            "embedding_model": model_name,
            "files": files_meta,
        },
        sort_keys=True,
    )
    return compute_sha256(canonical), json_files, files_meta


def _build_deterministic_chunks_and_ids(json_files: List[Path]) -> Tuple[List[Document], List[str]]:
    """Loads bundled source payloads and builds deduplicated chunks with deterministic IDs."""
    all_chunks: List[Document] = []
    all_ids: List[str] = []
    seen_ids = set()

    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            payload = json.load(f)
        chunks = _chunk_official_source_payload(payload)
        fallback_sid = jf.stem
        for chunk in chunks:
            sid = re.sub(
                r"[^a-zA-Z0-9._-]",
                "_",
                str(chunk.metadata.get("source_id") or fallback_sid),
            )
            cidx = chunk.metadata.get("chunk_index", len(all_chunks))
            cid = f"{sid}__chunk_{cidx}"
            if cid in seen_ids:
                suffix = 1
                while f"{cid}__{suffix}" in seen_ids:
                    suffix += 1
                cid = f"{cid}__{suffix}"
            seen_ids.add(cid)
            chunk.metadata["chunk_uid"] = cid
            all_chunks.append(chunk)
            all_ids.append(cid)

    return all_chunks, all_ids


def _write_official_manifest_snapshot(
    persist_dir: str,
    collection_name: str,
    collection_id: str,
    chunk_count: int,
    sources_dir: Optional[str] = None,
    embedding_model=None,
) -> None:
    content_version, json_files, _ = compute_bundled_sources_fingerprint(
        sources_dir=sources_dir,
        embedding_model=embedding_model,
        collection_name=collection_name,
    )
    if not content_version:
        return
    _write_manifest_atomic(
        _manifest_path(persist_dir, collection_name),
        {
            "schema_version": 3,
            "collection_name": collection_name,
            "collection_id": str(collection_id),
            "embedding_model": get_embedding_model_name(embedding_model),
            "content_version": content_version,
            "source_count": len(json_files),
            "chunk_count": int(chunk_count),
            "updated_at": _now_iso(),
        },
    )


def _is_official_index_current(
    persist_dir: str,
    collection_name: str,
    content_version: str,
    embedding_model=None,
) -> Tuple[bool, int]:
    """
    Checks under lock whether Chroma already holds an up-to-date, non-empty collection
    matching the bundled content_version, embedding model, and recorded collection UUID.
    """
    if not content_version:
        return False, 0

    canonical_dir = resolve_persist_dir(persist_dir)
    manifest = _read_manifest(_manifest_path(canonical_dir, collection_name))
    if not manifest:
        return False, 0

    if manifest.get("content_version") != content_version:
        return False, 0
    if manifest.get("embedding_model") != get_embedding_model_name(embedding_model):
        return False, 0

    expected_count = int(manifest.get("chunk_count") or 0)
    if expected_count <= 0:
        return False, 0

    try:
        client = get_persistent_chroma_client(canonical_dir)
        col = client.get_collection(name=collection_name)
        actual_count = int(col.count())
        if actual_count <= 0 or actual_count != expected_count:
            return False, actual_count
        if manifest.get("collection_id") and str(col.id) != str(manifest.get("collection_id")):
            return False, actual_count
        return True, actual_count
    except Exception:
        return False, 0


def upsert_source_chunks_in_chroma(
    source_id: str,
    chunks: List[Document],
    persist_dir: Optional[str] = None,
    embedding_model=None,
    collection_name: str = OFFICIAL_COLLECTION_NAME,
) -> int:
    """
    Incrementally updates chunks for a single source_id in ChromaDB without rebuilding
    or deleting the collection (preserving UUID handles for concurrent readers).
    """
    canonical_dir = resolve_persist_dir(persist_dir)
    if embedding_model is None:
        embedding_model = get_embedding_model()

    with chroma_collection_lock(canonical_dir, collection_name):
        client = get_persistent_chroma_client(canonical_dir)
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

        safe_sid = re.sub(r"[^a-zA-Z0-9._-]", "_", source_id)
        new_ids = [f"{safe_sid}__chunk_{c.metadata['chunk_index']}" for c in chunks]
        new_id_set = set(new_ids)

        if chunks:
            batch_size = 100
            for start in range(0, len(chunks), batch_size):
                vector_store.add_documents(
                    documents=chunks[start : start + batch_size],
                    ids=new_ids[start : start + batch_size],
                )
            logger.info(f"Incrementally indexed {len(chunks)} chunks for '{source_id}' into '{collection_name}'")

        # Prune obsolete chunk IDs for this source_id after upsert completes
        try:
            existing = vector_store.get(where={"source_id": source_id})
            existing_ids = existing.get("ids") or []
            obsolete_ids = [eid for eid in existing_ids if eid not in new_id_set]
            if obsolete_ids:
                vector_store.delete(ids=obsolete_ids)
                logger.info(f"Removed {len(obsolete_ids)} obsolete chunks for source_id='{source_id}'")
        except Exception as e:
            logger.warning(f"Cleanup check for '{source_id}' returned: {e}")

        try:
            col = client.get_collection(name=collection_name)
            _write_official_manifest_snapshot(
                persist_dir=canonical_dir,
                collection_name=collection_name,
                collection_id=str(col.id),
                chunk_count=col.count(),
                embedding_model=embedding_model,
            )
        except Exception as manifest_err:
            logger.debug(f"Manifest snapshot skipped after incremental upsert: {manifest_err}")

        return len(chunks)


def sync_official_sources(
    source_ids: Optional[List[str]] = None,
    force_reindex: bool = False,
    persist_dir: str = DEFAULT_PERSIST_DIR,
    embedding_model=None,
) -> Dict[str, Any]:
    """
    Runs controlled update detection across allowlisted official sources:
    - Respects robots.txt and rate limits.
    - Detects content changes via SHA-256 hash diffing.
    - Maintains version history in source_registry.json.
    - Incrementally updates only changed sources in ChromaDB.
    - Flags blocked/failed sources for manual review.
    """
    registry = load_source_registry()
    robots_cache: Dict[str, Any] = {}
    edistrict_session: Dict[str, Any] = {}
    if embedding_model is None:
        embedding_model = get_embedding_model()

    summary = {
        "checked": 0,
        "updated": 0,
        "unchanged": 0,
        "manual_or_blocked": 0,
        "total_chunks_indexed": 0,
        "details": [],
    }

    for entry in registry.get("sources", []):
        sid = entry["source_id"]
        if source_ids is not None and sid not in source_ids:
            continue

        summary["checked"] += 1
        now_ts = _now_iso()
        entry["last_checked_at"] = now_ts

        if not entry.get("allow_automated_fetch", False):
            summary["manual_or_blocked"] += 1
            summary["details"].append({"source_id": sid, "action": "manual_review", "status": entry.get("verification_status")})
            continue

        result = fetch_official_source(entry, robots_cache=robots_cache, edistrict_session_tokens=edistrict_session)
        if not result.get("ok"):
            is_transient = result["status"].startswith("http_5") or result["status"] == "timeout_unreachable"
            if is_transient and entry.get("content_hash") and entry.get("last_verified_at"):
                entry["notes"] = f"[{_today_date()}] Transient check issue ({result['status']}); keeping last verified snapshot ({entry['last_verified_at'][:10]})."
            else:
                entry["verification_status"] = result["status"]
                entry["notes"] = f"[{_today_date()}] Automated check status: {result['status']} ({result.get('error', '')})"
            summary["manual_or_blocked"] += 1
            summary["details"].append({"source_id": sid, "action": "flagged", "status": result["status"], "error": result.get("error")})
            continue

        new_content = result["content"]
        new_hash = compute_sha256(new_content)
        old_hash = entry.get("content_hash")

        entry["verification_status"] = "verified"
        entry["last_verified_at"] = now_ts
        entry["source_updated_at"] = result.get("source_updated_at") or entry.get("source_updated_at")

        if new_hash == old_hash and not force_reindex:
            summary["unchanged"] += 1
            summary["details"].append({"source_id": sid, "action": "unchanged", "version": entry.get("version", 1)})
            continue

        # Content is new or changed -> bump version & preserve history
        new_version = int(entry.get("version", 0)) + 1
        entry["version"] = new_version
        entry["content_hash"] = new_hash
        entry.setdefault("version_history", []).append({
            "version": new_version,
            "verified_at": now_ts,
            "content_hash": new_hash,
            "char_count": len(new_content),
        })

        bundled_path = save_bundled_source(
            entry=entry,
            content=new_content,
            doc_title=result.get("title", entry["service_name"]),
            pages=result.get("pages"),
        )
        with open(bundled_path, "r", encoding="utf-8") as bf:
            payload = json.load(bf)

        chunks = _chunk_official_source_payload(payload)
        added = upsert_source_chunks_in_chroma(
            source_id=sid,
            chunks=chunks,
            persist_dir=persist_dir,
            embedding_model=embedding_model,
        )
        summary["updated"] += 1
        summary["total_chunks_indexed"] += added
        summary["details"].append({"source_id": sid, "action": "indexed", "version": new_version, "chunks": added})

    save_source_registry(registry)
    return summary


def ingest_manual_official_document(
    file_path: str,
    service_name: str,
    category_id: str,
    department: str,
    jurisdiction: str,
    source_url: str,
    portal_url: Optional[str] = None,
    source_updated_at: Optional[str] = None,
    persist_dir: str = DEFAULT_PERSIST_DIR,
    embedding_model=None,
) -> Dict[str, Any]:
    """
    Allows an admin to manually upload an official downloaded document (PDF/DOCX/TXT)
    from an allowlisted official URL, registers it in source_registry.json, bundles it,
    and incrementally indexes it into the official Chroma collection.
    """
    if not is_url_allowlisted(source_url):
        raise ValueError(f"Source URL '{source_url}' is not on the approved official domain allowlist.")

    docs = load_single_document(file_path)
    if not docs:
        raise ValueError("Uploaded file yielded no readable text.")

    combined = "\n\n".join(d.page_content.strip() for d in docs if d.page_content.strip())
    if len(combined.strip()) < 50:
        raise ValueError("Uploaded file has insufficient extractable text (possibly a scanned image).")

    slug = re.sub(r"[^a-z0-9]+", "_", Path(file_path).stem.lower()).strip("_")
    source_id = f"manual_{slug}"
    now_ts = _now_iso()
    content_hash = compute_sha256(combined)

    registry = load_source_registry()
    existing_entry = next((s for s in registry["sources"] if s["source_id"] == source_id), None)
    version = (existing_entry.get("version", 0) + 1) if existing_entry else 1

    entry = {
        "source_id": source_id,
        "service_name": service_name,
        "category_id": category_id,
        "department": department,
        "jurisdiction": jurisdiction,
        "source_url": source_url,
        "portal_url": portal_url or source_url,
        "fetch_mode": "manual_upload",
        "allow_automated_fetch": False,
        "verification_status": "verified",
        "last_checked_at": now_ts,
        "last_verified_at": now_ts,
        "source_updated_at": source_updated_at or _today_date(),
        "content_hash": content_hash,
        "version": version,
        "version_history": (existing_entry.get("version_history", []) if existing_entry else []) + [{
            "version": version,
            "verified_at": now_ts,
            "content_hash": content_hash,
            "char_count": len(combined),
            "note": f"Manual upload: {Path(file_path).name}",
        }],
        "notes": f"Admin-verified manual official upload ({Path(file_path).name}).",
    }

    if existing_entry:
        registry["sources"] = [entry if s["source_id"] == source_id else s for s in registry["sources"]]
    else:
        registry["sources"].append(entry)
    save_source_registry(registry)

    pages = None
    if Path(file_path).suffix.lower() == ".pdf":
        pages = [(int(d.metadata.get("page", idx)), d.page_content.strip()) for idx, d in enumerate(docs)]

    bundled_path = save_bundled_source(entry, combined, service_name, pages=pages)
    with open(bundled_path, "r", encoding="utf-8") as bf:
        payload = json.load(bf)

    chunks = _chunk_official_source_payload(payload)
    added = upsert_source_chunks_in_chroma(source_id, chunks, persist_dir=persist_dir, embedding_model=embedding_model)
    return {"source_id": source_id, "version": version, "chunks": added}


def flag_stale_sources(max_age_days: int = STALE_THRESHOLD_DAYS) -> List[str]:
    """Marks verified sources older than max_age_days as 'needs_recheck' so stale data is flagged."""
    registry = load_source_registry()
    cutoff = datetime.now(timezone.utc).astimezone() - timedelta(days=max_age_days)
    flagged = []
    for entry in registry.get("sources", []):
        if entry.get("verification_status") == "verified" and entry.get("last_verified_at"):
            try:
                dt = datetime.fromisoformat(entry["last_verified_at"])
                if dt < cutoff:
                    entry["verification_status"] = "needs_recheck"
                    flagged.append(entry["source_id"])
            except Exception:
                pass
    if flagged:
        save_source_registry(registry)
    return flagged


def rebuild_official_index_from_bundled_sources(
    persist_dir: Optional[str] = None,
    embedding_model=None,
    collection_name: str = OFFICIAL_COLLECTION_NAME,
    sources_dir: Optional[str] = None,
    force_rebuild: bool = False,
) -> Tuple[int, int]:
    """
    Streamlit Cloud compatible, concurrency-safe index builder:
    Rebuilds or updates the official Chroma collection strictly from bundled JSON files
    using deterministic document IDs, version manifest checking, and in-place upsert
    without deleting active collections out from under concurrent readers/writers.
    """
    canonical_dir = resolve_persist_dir(persist_dir)
    resolved_sources_dir = (
        str(Path(sources_dir).expanduser().resolve())
        if sources_dir
        else OFFICIAL_SOURCES_DIR
    )
    if embedding_model is None:
        embedding_model = get_embedding_model()

    with chroma_collection_lock(canonical_dir, collection_name):
        content_version, json_files, _ = compute_bundled_sources_fingerprint(
            sources_dir=resolved_sources_dir,
            embedding_model=embedding_model,
            collection_name=collection_name,
        )
        if not json_files:
            return 0, 0

        if not force_rebuild:
            up_to_date, current_count = _is_official_index_current(
                persist_dir=canonical_dir,
                collection_name=collection_name,
                content_version=content_version,
                embedding_model=embedding_model,
            )
            if up_to_date:
                logger.info(
                    f"Collection '{collection_name}' is already up to date "
                    f"(version {content_version[:10]}, {current_count} chunks); skipping rebuild."
                )
                return len(json_files), current_count

        all_chunks, all_ids = _build_deterministic_chunks_and_ids(json_files)
        if not all_chunks:
            return len(json_files), 0

        client = get_persistent_chroma_client(canonical_dir)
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

        batch_size = 100
        try:
            for start in range(0, len(all_chunks), batch_size):
                vector_store.add_documents(
                    documents=all_chunks[start : start + batch_size],
                    ids=all_ids[start : start + batch_size],
                )
        except Exception as err:
            err_msg = str(err).lower()
            is_dim_error = "dimension" in err_msg
            logger.warning(
                f"Official index upsert encountered '{err}'; attempting safe recovery under lock..."
            )
            if is_dim_error:
                try:
                    client.delete_collection(name=collection_name)
                except Exception:
                    pass
            reset_chroma_client_cache()
            client = get_persistent_chroma_client(canonical_dir)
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
            for start in range(0, len(all_chunks), batch_size):
                vector_store.add_documents(
                    documents=all_chunks[start : start + batch_size],
                    ids=all_ids[start : start + batch_size],
                )

        # Prune any stale IDs from earlier versions without dropping the collection UUID
        col = client.get_collection(name=collection_name)
        target_id_set = set(all_ids)
        try:
            existing_ids = set((col.get(include=[]) or {}).get("ids") or [])
            stale_ids = list(existing_ids - target_id_set)
            if stale_ids:
                for start in range(0, len(stale_ids), batch_size):
                    col.delete(ids=stale_ids[start : start + batch_size])
                logger.info(f"Pruned {len(stale_ids)} stale chunk IDs from '{collection_name}'.")
        except Exception as prune_err:
            logger.warning(f"Stale ID pruning warning on '{collection_name}': {prune_err}")

        final_count = col.count()
        _write_official_manifest_snapshot(
            persist_dir=canonical_dir,
            collection_name=collection_name,
            collection_id=str(col.id),
            chunk_count=final_count,
            sources_dir=resolved_sources_dir,
            embedding_model=embedding_model,
        )
        logger.info(
            f"Indexed '{collection_name}' cleanly from {len(json_files)} bundled official sources "
            f"({final_count} chunks, collection_id={col.id}, version={content_version[:10]})."
        )
        return len(json_files), final_count


def bootstrap_official_index_if_needed(
    persist_dir: Optional[str] = None,
    embedding_model=None,
    collection_name: str = OFFICIAL_COLLECTION_NAME,
    sources_dir: Optional[str] = None,
    force_rebuild: bool = False,
) -> bool:
    """
    Concurrency-safe official index bootstrapper:
    Acquires a re-entrant thread + file lock so simultaneous Streamlit sessions or
    health-check probes never trigger overlapping rebuilds or delete_collection races.
    Returns True if indexing/recovery ran, False if collection & manifest were already valid.
    """
    canonical_dir = resolve_persist_dir(persist_dir)
    resolved_sources_dir = (
        str(Path(sources_dir).expanduser().resolve())
        if sources_dir
        else OFFICIAL_SOURCES_DIR
    )
    if embedding_model is None:
        embedding_model = get_embedding_model()

    with chroma_collection_lock(canonical_dir, collection_name):
        content_version, json_files, _ = compute_bundled_sources_fingerprint(
            sources_dir=resolved_sources_dir,
            embedding_model=embedding_model,
            collection_name=collection_name,
        )
        if not json_files:
            return False

        if not force_rebuild:
            up_to_date, _ = _is_official_index_current(
                persist_dir=canonical_dir,
                collection_name=collection_name,
                content_version=content_version,
                embedding_model=embedding_model,
            )
            if up_to_date:
                return False

        _, chunks_count = rebuild_official_index_from_bundled_sources(
            persist_dir=canonical_dir,
            embedding_model=embedding_model,
            collection_name=collection_name,
            sources_dir=resolved_sources_dir,
            force_rebuild=force_rebuild,
        )
        return chunks_count > 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    print("=" * 70)
    print(" FormFix AI — Official Government Sources Ingestion Pipeline")
    print("=" * 70)
    res = sync_official_sources()
    print(json.dumps(res, indent=2))
