import streamlit as st
import os
import re
import math
import jwt
import json
import shutil
import hashlib
import urllib.parse
from datetime import date
from difflib import SequenceMatcher
from dotenv import load_dotenv
import pdfplumber
import pymupdf
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from groq import Groq
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from streamlit_oauth import OAuth2Component
from streamlit_cookies_controller import CookieController

# --- GLOBAL SHARED DATABASE & RETRIEVAL CONSTANTS ---
DB_FILE = "global_quota.json"
DAILY_LIMIT = 80
SESSIONS_DIR = "user_sessions"
MAX_CONTEXT_CHARS = 16000  # ~4K tokens, safely under Groq's 8K TPM free-tier limit

SUMMARY_TRIGGERS = (
    "summarize", "summarise", "summary", "overview", "tldr", "tl;dr",
    "what is this pdf about", "what are these pdfs about",
    "what is this document about", "what are these documents about",
    "what is this file about", "what are these files about",
    "what are the uploaded", "what is in this", "what is in these",
    "what does this pdf contain", "what do these pdfs contain",
    "key takeaways", "main points", "main ideas", "executive summary",
    "entire document", "whole document", "all pdfs", "all documents",
    "explain this pdf", "explain these pdfs", "about this pdf", "about these pdfs",
    "give me the gist", "brief me on"
)

SUMMARY_ROOTS = ("summarize", "summarise", "summary", "overview", "tldr", "recap")

EXHAUSTIVE_TRIGGERS = (
    "all ", "every ", "list all", "complete list", "full list",
    "entire ", "extract all", "each ", "everything about", "show all"
)

COMPARISON_TRIGGERS = (
    "compare", "comparison", "difference between", "differences between",
    " vs ", " vs.", "versus"
)

GENERIC_STOP_WORDS = {
    "all", "the", "of", "in", "on", "at", "to", "for", "from", "with", "by", "and", "or",
    "this", "that", "these", "those", "pdf", "pdfs", "document", "documents", "file", "files",
    "uploaded", "give", "me", "can", "you", "could", "please", "list", "every", "complete",
    "full", "entire", "show", "tell", "find", "extract", "get", "what", "about", "which",
    "who", "where", "when", "why", "how", "are", "is", "was", "were", "does", "did", "have",
    "has", "summarize", "summarise", "summary", "overview", "explain", "describe", "only",
    "main", "key", "points", "takeaways", "items", "details", "content", "contents", "inside",
    "each", "there", "here", "any", "into", "onto", "also", "need", "want", "now", "questions",
    "question", "compare", "comparison", "difference", "differences", "versus"
}

ABBREV_END_RE = re.compile(
    r"(?:\b(?:dr|mr|ms|mrs|prof|st|vs|no|rs|jr|sr|eg|ie|etc|inc|ltd|fig|ch|sec|pp)|\.[a-z])\.$",
    re.IGNORECASE
)

ITEM_LINE_RE = re.compile(
    r"^\s*(?:"
    r"(?:Q|Question|Problem|Ex(?:ercise)?|Clause|Rule|Section|Article|Step|Theorem|Def(?:inition)?)\s*#?\d+[\.\):\-]\s+.+"
    r"|\d{1,3}[\.\)]\s+[A-Z].+"
    r"|(?:[-*•])\s+.+"
    r")"
)

def get_global_quota():
    today = str(date.today())
    if not os.path.exists(DB_FILE):
        return DAILY_LIMIT
    with open(DB_FILE, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
            if data.get("date") != today:
                return DAILY_LIMIT
            return data.get("quota", DAILY_LIMIT)
        except json.JSONDecodeError:
            return DAILY_LIMIT

def update_global_quota(new_quota):
    today = str(date.today())
    data = {"date": today, "quota": new_quota}
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f)

# --- PER-USER PERSISTENCE FUNCTIONS ---
def get_user_dir(email):
    user_hash = hashlib.sha256(email.lower().encode()).hexdigest()[:16]
    path = os.path.join(SESSIONS_DIR, user_hash)
    os.makedirs(path, exist_ok=True)
    return path

def save_user_messages(email, messages):
    path = os.path.join(get_user_dir(email), "messages.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)

def save_user_metadata(email, file_status, uploaded_files):
    path = os.path.join(get_user_dir(email), "metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"file_status": file_status, "uploaded_files": uploaded_files}, f, ensure_ascii=False, indent=2)

def save_user_pages(email, pages):
    path = os.path.join(get_user_dir(email), "pages.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False)

def save_user_vectorstore(email, vectorstore):
    faiss_path = os.path.join(get_user_dir(email), "faiss_index")
    vectorstore.save_local(faiss_path)

def load_user_workspace(email):
    user_dir = get_user_dir(email)
    messages_path = os.path.join(user_dir, "messages.json")
    meta_path = os.path.join(user_dir, "metadata.json")
    pages_path = os.path.join(user_dir, "pages.json")
    faiss_path = os.path.join(user_dir, "faiss_index")

    if os.path.exists(messages_path):
        try:
            with open(messages_path, "r", encoding="utf-8") as f:
                st.session_state.messages = json.load(f)
        except Exception:
            st.session_state.messages = []

    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                st.session_state.file_status = meta.get("file_status", [])
                st.session_state.uploaded_files = meta.get("uploaded_files", [])
        except Exception:
            pass

    if os.path.exists(pages_path):
        try:
            with open(pages_path, "r", encoding="utf-8") as f:
                st.session_state.all_pages = json.load(f)
        except Exception:
            st.session_state.all_pages = []

    if os.path.exists(faiss_path):
        try:
            embeddings = get_embeddings()
            st.session_state.vectorstore = FAISS.load_local(
                faiss_path, embeddings, allow_dangerous_deserialization=True
            )
        except Exception as e:
            print(f"Failed to reload FAISS index: {e}")

def clear_user_documents(email):
    user_dir = get_user_dir(email)
    for target in ("faiss_index", "metadata.json", "pages.json"):
        path = os.path.join(user_dir, target)
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.exists(path):
            os.remove(path)

# --- CONFIGURATION ---
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
client_id = os.getenv("GOOGLE_CLIENT_ID")
client_secret = os.getenv("GOOGLE_CLIENT_SECRET")
redirect_uri = os.getenv("REDIRECT_URI", "http://localhost:8501/component/streamlit_oauth.authorize_button")
groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

if not groq_api_key:
    try:
        if "GROQ_API_KEY" in st.secrets:
            groq_api_key = st.secrets["GROQ_API_KEY"]
            client_id = st.secrets.get("GOOGLE_CLIENT_ID", client_id)
            client_secret = st.secrets.get("GOOGLE_CLIENT_SECRET", client_secret)
            redirect_uri = st.secrets.get("REDIRECT_URI", redirect_uri)
            groq_model = st.secrets.get("GROQ_MODEL", groq_model)
    except Exception:
        pass

if not groq_api_key:
    st.error("CRITICAL ERROR: GROQ_API_KEY not found in environment variables.")
    st.stop()

try:
    groq_client = Groq(api_key=groq_api_key)
except Exception as e:
    st.error(f"Failed to initialize Groq Client: {e}")
    st.stop()

@st.cache_resource
def get_ocr_reader():
    return RapidOCR()

ocr_reader = get_ocr_reader()

# --- PAGE CONFIG ---
st.set_page_config(page_title="CleverDocs", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

# --- CSS STYLES ---
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #ffffff; }
    [data-testid="stSidebar"] { background-color: #161b22; }
    .neon-text { font-size: 3.5rem; font-weight: 800; background: -webkit-linear-gradient(45deg, #00f260, #0575E6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-align: center; margin-bottom: 30px; }
    .status-box { padding: 10px; border-radius: 5px; margin-bottom: 5px; }
    .status-success { background-color: #0e4429; border: 1px solid #00f260; color: #00f260; }
    .status-error { background-color: #4c1d1d; border: 1px solid #ff4b4b; color: #ff4b4b; }
</style>
""", unsafe_allow_html=True)

# --- PDF EXTRACTION & HEADING DETECTION (DOCUMENT-AGNOSTIC) ---
def extract_page_headings(pymupdf_page):
    """Detect probable section headings from font size, boldness, and vertical position."""
    headings = []
    body_size = 10.0
    try:
        page_height = pymupdf_page.rect.height or 1.0
        blocks = pymupdf_page.get_text("dict").get("blocks", [])
        all_sizes = []
        lines_info = []

        for block in blocks:
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                text = "".join(s.get("text", "") for s in spans).strip()
                if not text:
                    continue
                max_size = max(s.get("size", 0.0) for s in spans)
                is_bold = any(
                    ("bold" in s.get("font", "").lower()) or bool(s.get("flags", 0) & 16)
                    for s in spans
                )
                y_ratio = line.get("bbox", [0, 0, 0, 0])[1] / page_height
                for s in spans:
                    s_text = s.get("text", "").strip()
                    if s_text:
                        all_sizes.extend([s.get("size", 0.0)] * min(len(s_text), 20))
                lines_info.append({
                    "text": text,
                    "size": round(max_size, 1),
                    "bold": is_bold,
                    "y_ratio": round(y_ratio, 3)
                })

        if not all_sizes:
            return headings, body_size

        body_size = round(float(np.median(all_sizes)), 1)
        for info in lines_info:
            word_count = len(info["text"].split())
            if 1 <= word_count <= 14 and len(info["text"]) <= 120:
                is_enlarged = info["size"] >= body_size + 1.5
                is_top_bold = info["bold"] and info["size"] >= body_size and info["y_ratio"] < 0.25
                if is_enlarged or is_top_bold:
                    headings.append({
                        "text": info["text"],
                        "size": info["size"],
                        "bold": info["bold"],
                        "enlarged": is_enlarged,
                        "y_ratio": info["y_ratio"]
                    })
    except Exception:
        pass
    return headings, body_size

def get_pdf_documents(pdf_docs):
    documents = []
    all_pages = []
    file_status = []

    for pdf in pdf_docs:
        pymupdf_doc = None
        try:
            pdf.seek(0)
            pdf_bytes = pdf.read()
            pdf.seek(0)
            file_docs = []
            file_page_records = []

            try:
                pymupdf_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            except Exception:
                pymupdf_doc = None

            # 1. Native Digital Text Extraction (page-by-page)
            with pdfplumber.open(pdf) as pdf_reader:
                for page_idx, page in enumerate(pdf_reader.pages):
                    content = (page.extract_text() or "").strip()
                    if content:
                        headings, body_size = [], 10.0
                        if pymupdf_doc is not None and page_idx < len(pymupdf_doc):
                            headings, body_size = extract_page_headings(pymupdf_doc.load_page(page_idx))

                        file_docs.append(
                            Document(
                                page_content=content,
                                metadata={"source": pdf.name, "page": page_idx + 1}
                            )
                        )
                        file_page_records.append({
                            "source": pdf.name,
                            "page": page_idx + 1,
                            "text": content,
                            "headings": headings,
                            "body_size": body_size
                        })

            # 2. Local RapidOCR Fallback at 200 DPI (for scanned/image-only PDFs)
            if not file_docs and pymupdf_doc is not None:
                try:
                    for page_num in range(len(pymupdf_doc)):
                        page = pymupdf_doc.load_page(page_num)
                        pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csRGB)
                        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)

                        ocr_results, _ = ocr_reader(img_array)
                        if ocr_results:
                            page_text = " ".join(result[1] for result in ocr_results).strip()
                            if page_text:
                                file_docs.append(
                                    Document(
                                        page_content=page_text,
                                        metadata={"source": pdf.name, "page": page_num + 1}
                                    )
                                )
                                file_page_records.append({
                                    "source": pdf.name,
                                    "page": page_num + 1,
                                    "text": page_text,
                                    "headings": [],
                                    "body_size": 10.0
                                })
                except Exception as ocr_e:
                    print(f"RapidOCR Fallback Failed for {pdf.name}: {ocr_e}")

            if not file_docs:
                file_status.append({"name": pdf.name, "status": "failed", "msg": "Completely Unreadable"})
            else:
                documents.extend(file_docs)
                all_pages.extend(file_page_records)
                file_status.append({"name": pdf.name, "status": "success", "msg": f"Read Successfully ({len(file_docs)} pages)"})

        except Exception as e:
            print(f"Error processing {pdf.name}: {e}")
            file_status.append({"name": pdf.name, "status": "failed", "msg": "Error Processing File"})
        finally:
            if pymupdf_doc is not None:
                pymupdf_doc.close()

    return documents, all_pages, file_status

def get_document_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    return text_splitter.split_documents(documents)

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def get_vectorstore(doc_chunks):
    embeddings = get_embeddings()
    return FAISS.from_documents(documents=doc_chunks, embedding=embeddings)

def get_file_manifest(uploaded_files, all_pages):
    counts = {}
    for p in all_pages:
        counts[p["source"]] = counts.get(p["source"], 0) + 1
    if not uploaded_files:
        return "Unknown"
    return ", ".join(f"{f} ({counts.get(f, '?')} pages)" for f in uploaded_files)

# --- UNIVERSAL 3-MODE RETRIEVAL ROUTER ---
def _norm(text):
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()

def _is_fuzzy_summary_word(word):
    if len(word) < 5:
        return False
    return any(SequenceMatcher(None, word, root).ratio() >= 0.80 for root in SUMMARY_ROOTS)

def _extract_topic_terms(text, excluded_files=None):
    file_tokens = set()
    if excluded_files:
        for f in excluded_files:
            file_tokens.update(_norm(os.path.splitext(f)[0]).split())
    terms = []
    for w in _norm(text).split():
        if w in GENERIC_STOP_WORDS or _is_fuzzy_summary_word(w) or w in file_tokens:
            continue
        if w.isdigit() or len(w) > 2:
            stemmed = w[:-1] if (not w.isdigit() and w.endswith("s") and len(w) > 4) else w
            if stemmed not in terms:
                terms.append(stemmed)
    return terms

def split_subqueries(prompt):
    """Split multi-question messages (jammed like 'PDF.Now' or spaced like 'PDF. Now' or 'charge? Compare')."""
    rough = re.split(r"\n+", prompt.strip())
    refined = []
    for block in rough:
        block = block.strip()
        if not block:
            continue
        parts = []
        last = 0
        for m in re.finditer(r"([A-Za-z0-9\)]{2}[.?!])\s*(?=[A-Z][a-z])", block):
            end_pos = m.end(1)
            prefix = block[last:end_pos]
            punct = m.group(1)[-1]
            if punct == "." and ABBREV_END_RE.search(prefix.strip()):
                continue
            parts.append(prefix.strip())
            last = m.end()
        tail = block[last:].strip()
        if tail:
            parts.append(tail)
        refined.extend(p for p in parts if p)

    meaningful = [s for s in refined if len(s.split()) >= 3]
    if len(meaningful) >= 2:
        return meaningful
    return [prompt.strip()]

def detect_mentioned_files(query, uploaded_files):
    q_lower = query.lower()
    q_norm = _norm(query)
    mentioned = []
    for fname in uploaded_files:
        stem_norm = _norm(os.path.splitext(fname)[0])
        if fname.lower() in q_lower or (len(stem_norm) >= 4 and stem_norm in q_norm):
            mentioned.append(fname)
    return mentioned

def is_summary_query(query):
    q = query.lower()
    if any(trigger in q for trigger in SUMMARY_TRIGGERS):
        return True
    return any(_is_fuzzy_summary_word(w) for w in _norm(q).split())

def is_exhaustive_query(query):
    q = query.lower()
    return any(trigger in q for trigger in EXHAUSTIVE_TRIGGERS)

def is_comparison_query(query):
    q = query.lower()
    return any(trigger in q for trigger in COMPARISON_TRIGGERS)

def extract_query_windows(text, topic_terms, window_lines=2, max_chars=2000):
    """Pull only matching lines ± window_lines from a long page so multiple pages fit in budget."""
    lines = text.splitlines()
    if len(text) <= max_chars or not lines:
        return text[:max_chars] + ("\n...[truncated]" if len(text) > max_chars else "")

    hit_indices = []
    for i, line in enumerate(lines):
        ln = _norm(line)
        if any(re.search(rf"\b{re.escape(t)}", ln) for t in topic_terms):
            hit_indices.append(i)
    if not hit_indices:
        return text[:max_chars] + ("\n...[truncated]" if len(text) > max_chars else "")

    spans = []
    for idx in hit_indices:
        lo = max(0, idx - window_lines)
        hi = min(len(lines) - 1, idx + window_lines)
        if spans and lo <= spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
        else:
            spans.append((lo, hi))

    chunks = []
    used = 0
    for lo, hi in spans:
        chunk = "\n".join(lines[lo:hi + 1])
        if used + len(chunk) > max_chars and chunks:
            break
        chunks.append(chunk)
        used += len(chunk) + 6

    out = "\n...\n".join(chunks)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n...[truncated]"
    return out

def extract_compact_items(page_text, headings=None, topic_terms=None, max_fallback_chars=1200):
    """Extract headings and numbered/labeled/bulleted items so exhaustive queries cover every page."""
    picked = []
    seen = set()
    heading_texts = {h["text"].strip() for h in (headings or [])}
    for line in page_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s in heading_texts or ITEM_LINE_RE.match(s):
            if s not in seen:
                seen.add(s)
                picked.append(s)
    if picked:
        return "\n".join(picked)
    if topic_terms:
        return extract_query_windows(page_text, topic_terms, window_lines=2, max_chars=max_fallback_chars)
    return page_text[:max_fallback_chars] + ("\n...[truncated]" if len(page_text) > max_fallback_chars else "")

def format_block(source, page, text):
    return (
        f"=== START DOCUMENT: {source} | PAGE: {page} ===\n"
        f"{text}\n"
        f"=== END DOCUMENT: {source} | PAGE: {page} ==="
    )

def build_balanced_summary_blocks(candidate_pages, max_chars=MAX_CONTEXT_CHARS):
    """Distribute context evenly across PDFs; prioritize substantive pages and truncate rather than skip."""
    by_file = {}
    for p in candidate_pages:
        by_file.setdefault(p["source"], []).append(p)
    for fname in by_file:
        by_file[fname].sort(key=lambda x: x["page"])

    total_all = sum(len(p["text"]) for p in candidate_pages)
    if total_all <= max_chars:
        blocks = [
            ((p["source"], p["page"], "full"), format_block(p["source"], p["page"], p["text"]))
            for p in candidate_pages
        ]
        note = f"Complete content provided: all {len(candidate_pages)} readable page(s) across {len(by_file)} document(s)."
        return blocks, note

    # Allocate budget fairly with unused-budget redistribution from shorter PDFs
    file_sizes = {f: sum(len(p["text"]) for p in plist) for f, plist in by_file.items()}
    budgets = {}
    remaining_files = list(by_file.keys())
    remaining_budget = max_chars

    while remaining_files:
        share = remaining_budget // len(remaining_files)
        small = [f for f in remaining_files if file_sizes[f] <= share]
        if not small:
            for f in remaining_files:
                budgets[f] = share
            break
        for f in small:
            budgets[f] = file_sizes[f]
            remaining_budget -= file_sizes[f]
            remaining_files.remove(f)

    selected_blocks = []
    coverage_parts = []

    for fname, plist in by_file.items():
        budget = max(800, budgets.get(fname, max_chars // len(by_file)))
        total_f = sum(len(p["text"]) for p in plist)

        if total_f <= budget:
            chosen = plist
            coverage_parts.append(f"{fname}: all {len(plist)} page(s)")
        else:
            # Defer near-empty trailing boilerplate pages (<120 chars) behind substantive pages
            sub_indices = [i for i, p in enumerate(plist) if len(p["text"].strip()) >= 120]
            tiny_indices = [i for i, p in enumerate(plist) if len(p["text"].strip()) < 120]
            if not sub_indices:
                sub_indices = list(range(len(plist)))
                tiny_indices = []

            order = [sub_indices[0]]
            if len(sub_indices) > 1:
                order.append(sub_indices[-1])
            mid_indices = sub_indices[1:-1]
            if mid_indices:
                queue = [(0, len(mid_indices) - 1)]
                while queue:
                    lo, hi = queue.pop(0)
                    if lo > hi:
                        continue
                    mid = (lo + hi) // 2
                    order.append(mid_indices[mid])
                    queue.append((lo, mid - 1))
                    queue.append((mid + 1, hi))
            order.extend(tiny_indices)

            chosen_map = {}
            used = 0
            truncated_pages = []
            for idx in order:
                if used >= budget:
                    break
                p_text = plist[idx]["text"]
                remaining = budget - used
                if len(p_text) <= remaining:
                    chosen_map[idx] = p_text
                    used += len(p_text)
                elif remaining >= 400 and len(p_text.strip()) >= 120:
                    chosen_map[idx] = p_text[:remaining] + "\n...[truncated]"
                    used += remaining
                    truncated_pages.append(plist[idx]["page"])
                    break

            chosen = [{**plist[idx], "text": chosen_map[idx]} for idx in sorted(chosen_map.keys())]
            page_nums = ", ".join(
                f"{p['page']}*" if p["page"] in truncated_pages else str(p["page"]) for p in chosen
            )
            trunc_note = " (*truncated)" if truncated_pages else ""
            coverage_parts.append(f"{fname}: pages [{page_nums}]{trunc_note} of {len(plist)} total")

        for p in chosen:
            selected_blocks.append(
                ((p["source"], p["page"], "full"), format_block(p["source"], p["page"], p["text"]))
            )

    note = "Partial coverage due to size limits — " + "; ".join(coverage_parts) + "."
    return selected_blocks, note

def find_section_pages(candidate_pages, query, excluded_files=None):
    """Locate matching section(s) using phrase + layout heading scoring; prevents stray single-word hits."""
    topic_terms = _extract_topic_terms(query, excluded_files=excluded_files)
    if not topic_terms:
        return []

    bigrams = [f"{topic_terms[i]} {topic_terms[i + 1]}" for i in range(len(topic_terms) - 1)]
    min_hits = 1 if len(topic_terms) == 1 else 2

    by_file = {}
    for p in candidate_pages:
        by_file.setdefault(p["source"], []).append(p)
    for fname in by_file:
        by_file[fname].sort(key=lambda x: x["page"])

    matched_pages = []
    seen_keys = set()

    for fname, plist in by_file.items():
        candidates = []

        for idx, pg in enumerate(plist):
            best_pg_score = 0.0
            best_pg_heading = None

            for h in pg.get("headings", []):
                h_norm = _norm(h["text"])
                term_hits = sum(1 for t in topic_terms if re.search(rf"\b{re.escape(t)}", h_norm))
                phrase_hits = sum(1 for bg in bigrams if bg in h_norm)
                if term_hits == 0:
                    continue
                if phrase_hits == 0 and term_hits < min_hits and len(h_norm.split()) > 3:
                    continue
                score = term_hits * 10.0 + phrase_hits * 15.0
                if h.get("enlarged"):
                    score += 4.0 + max(0.0, h["size"] - pg.get("body_size", 10.0))
                if h.get("y_ratio", 1.0) < 0.25:
                    score += 2.0
                if score > best_pg_score:
                    best_pg_score = score
                    best_pg_heading = h

            # Secondary fallback for scanned/flat-font PDFs: top 5 lines
            if best_pg_score == 0.0:
                top_lines = " ".join(pg["text"].splitlines()[:5])
                top_norm = _norm(top_lines)
                top_hits = sum(1 for t in topic_terms if re.search(rf"\b{re.escape(t)}", top_norm))
                top_phrase = sum(1 for bg in bigrams if bg in top_norm)
                if top_phrase > 0 or top_hits >= min_hits:
                    best_pg_score = top_hits * 6.0 + top_phrase * 12.0

            if best_pg_score >= 10.0 or (len(topic_terms) == 1 and best_pg_score >= 6.0):
                candidates.append((best_pg_score, idx, best_pg_heading))

        if not candidates:
            continue

        candidates.sort(key=lambda x: -x[0])
        top_score = candidates[0][0]
        picked = (
            [c for c in candidates if c[0] >= max(10.0, top_score * 0.60)][:2]
            if len(candidates) > 1 else [candidates[0]]
        )

        for _, best_idx, best_heading in picked:
            section_slice = [plist[best_idx]]
            if best_heading and best_heading.get("enlarged"):
                boundary_size = best_heading["size"] - 0.8
                for idx in range(best_idx + 1, len(plist)):
                    next_pg = plist[idx]
                    starts_new_section = any(
                        h.get("enlarged") and h["size"] >= boundary_size and h.get("y_ratio", 1.0) < 0.30
                        for h in next_pg.get("headings", [])
                    )
                    if starts_new_section:
                        break
                    section_slice.append(next_pg)
            else:
                for idx in range(best_idx + 1, min(len(plist), best_idx + 4)):
                    p_norm = _norm(plist[idx]["text"])
                    if any(re.search(rf"\b{re.escape(t)}", p_norm) for t in topic_terms):
                        section_slice.append(plist[idx])

            for pg in section_slice:
                key = (pg["source"], pg["page"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    matched_pages.append(pg)

    matched_pages.sort(key=lambda x: (x["source"], x["page"]))
    return matched_pages

def _retrieve_single_blocks(user_prompt, vectorstore, all_pages, uploaded_files, max_chars):
    mentioned_files = detect_mentioned_files(user_prompt, uploaded_files)
    candidate_pages = [p for p in all_pages if not mentioned_files or p["source"] in mentioned_files]
    topic_terms = _extract_topic_terms(user_prompt, excluded_files=mentioned_files)

    summary_flag = is_summary_query(user_prompt)
    exhaustive_flag = is_exhaustive_query(user_prompt)
    comparison_flag = is_comparison_query(user_prompt)

    # MODE 1: Global or single-file summary (handles typos like "ummarize only ticket01.pdf")
    if candidate_pages and summary_flag and len(topic_terms) == 0:
        return build_balanced_summary_blocks(candidate_pages, max_chars)

    # MODE 2: Layout-aware exhaustive / topic-summary retrieval
    if candidate_pages and (exhaustive_flag or summary_flag) and topic_terms:
        sec_pages = find_section_pages(candidate_pages, user_prompt, excluded_files=mentioned_files)
        if sec_pages:
            total_chars = sum(len(p["text"]) for p in sec_pages)
            if total_chars <= max_chars:
                blocks = [
                    ((p["source"], p["page"], "full"), format_block(p["source"], p["page"], p["text"]))
                    for p in sec_pages
                ]
                refs = ", ".join(f"{p['source']} p.{p['page']}" for p in sec_pages)
                return blocks, f"Complete matched section pages provided: [{refs}]."
            else:
                if exhaustive_flag:
                    # Keep EVERY matched page using compact item/heading extraction
                    per_page_cap = max(500, (max_chars - len(sec_pages) * 110) // len(sec_pages))
                    blocks = []
                    truncated_any = False
                    for p in sec_pages:
                        compact = extract_compact_items(
                            p["text"],
                            p.get("headings"),
                            topic_terms=topic_terms,
                            max_fallback_chars=per_page_cap
                        )
                        if len(compact) > per_page_cap:
                            compact = compact[:per_page_cap] + "\n...[truncated]"
                            truncated_any = True
                        blocks.append((
                            (p["source"], p["page"], "window", compact[:80]),
                            format_block(p["source"], p["page"], compact)
                        ))
                    refs = ", ".join(f"{p['source']} p.{p['page']}" for p in sec_pages)
                    status = (
                        "compact extracted items (some truncated)"
                        if truncated_any else "compact extracted items from all matched pages"
                    )
                    return blocks, f"Partial text ({status}): [{refs}]."
                else:
                    # Non-exhaustive: preserve reading order instead of dropping interior pages
                    selected = []
                    used = 0
                    for p in sec_pages:
                        if used + len(p["text"]) <= max_chars:
                            selected.append(p)
                            used += len(p["text"])
                        elif not selected:
                            selected.append({**p, "text": p["text"][:max_chars] + "\n...[truncated]"})
                            break
                    blocks = [
                        ((p["source"], p["page"], "full"), format_block(p["source"], p["page"], p["text"]))
                        for p in selected
                    ]
                    inc_refs = ", ".join(f"{p['source']} p.{p['page']}" for p in selected)
                    all_refs = ", ".join(f"{p['source']} p.{p['page']}" for p in sec_pages)
                    return blocks, f"Partial section coverage — included [{inc_refs}] of matched [{all_refs}]."

    # Comparison boost: if comparing parts of a short PDF (<=4 pages), include all its pages
    if candidate_pages and comparison_flag and topic_terms:
        by_file = {}
        for p in candidate_pages:
            by_file.setdefault(p["source"], []).append(p)
        file_scores = []
        for fname, plist in by_file.items():
            combined_norm = _norm(" ".join(p["text"] for p in plist))
            stem_bonus = 3 if any(t in _norm(fname) for t in topic_terms) else 0
            hits = sum(1 for t in topic_terms if re.search(rf"\b{re.escape(t)}", combined_norm)) + stem_bonus
            if hits >= 2:
                file_scores.append((hits, fname, sorted(plist, key=lambda x: x["page"])))
        if file_scores:
            file_scores.sort(key=lambda x: -x[0])
            _, best_fname, best_plist = file_scores[0]
            if len(best_plist) <= 4 and sum(len(p["text"]) for p in best_plist) <= max_chars:
                blocks = [
                    ((p["source"], p["page"], "full"), format_block(p["source"], p["page"], p["text"]))
                    for p in best_plist
                ]
                refs = ", ".join(f"{p['source']} p.{p['page']}" for p in best_plist)
                return blocks, f"Complete document provided for comparison: [{refs}]."

    # MODE 3: Hybrid IDF-scored lexical + windowed + FAISS semantic search
    blocks = []
    used_chars = 0
    included_full_pages = set()
    included_chunk_sigs = set()

    if candidate_pages and topic_terms:
        min_lex_hits = 2 if len(topic_terms) >= 3 else 1
        n_pages = max(1, len(candidate_pages))
        doc_freq = {}
        for t in topic_terms:
            df = sum(1 for p in candidate_pages if re.search(rf"\b{re.escape(t)}", _norm(p["text"])))
            doc_freq[t] = math.log((n_pages + 1) / (df + 1)) + 1.0

        lex_scored = []
        for p in candidate_pages:
            p_norm = _norm(p["text"])
            matched = [t for t in topic_terms if re.search(rf"\b{re.escape(t)}", p_norm)]
            if len(matched) >= min_lex_hits:
                idf_score = sum(doc_freq[t] for t in matched)
                lex_scored.append((idf_score, len(matched), p))
        lex_scored.sort(key=lambda x: (-x[0], -x[1], x[2]["source"], x[2]["page"]))

        top_lex = lex_scored[:3]
        if top_lex:
            lex_budget = int(max_chars * 0.78)
            for idx, (_, _, p) in enumerate(top_lex):
                remaining = lex_budget - used_chars
                if remaining < 400:
                    break
                remaining_pages = len(top_lex) - idx
                budget_here = min(max(700, remaining // remaining_pages), remaining)
                if len(p["text"]) <= budget_here:
                    text = p["text"]
                    key = (p["source"], p["page"], "full")
                    included_full_pages.add((p["source"], p["page"]))
                else:
                    text = extract_query_windows(
                        p["text"], topic_terms, window_lines=2, max_chars=budget_here
                    )
                    key = (p["source"], p["page"], "window", text[:80])
                blocks.append((key, format_block(p["source"], p["page"], text)))
                used_chars += len(text)

    # Augment with FAISS semantic chunks (skipping pages already included in full)
    search_k = 12 if (summary_flag or exhaustive_flag) else 8
    faiss_docs = vectorstore.similarity_search(user_prompt, k=search_k)
    if mentioned_files:
        filtered = [d for d in faiss_docs if d.metadata.get("source") in mentioned_files]
        if filtered:
            faiss_docs = filtered

    for doc in faiss_docs:
        src = doc.metadata.get("source", "Unknown")
        pg = doc.metadata.get("page", "?")
        if (src, pg) in included_full_pages:
            continue
        sig = (src, pg, doc.page_content[:80])
        if sig in included_chunk_sigs:
            continue
        if used_chars + len(doc.page_content) > max_chars and blocks:
            continue
        included_chunk_sigs.add(sig)
        blocks.append((sig, format_block(src, pg, doc.page_content)))
        used_chars += len(doc.page_content)

    # Summarize exact pages included
    page_summary = {}
    for key, _ in blocks:
        page_summary.setdefault(key[0], set()).add(key[1])
    refs = "; ".join(f"{s} pages {sorted(list(pgs))}" for s, pgs in page_summary.items()) or "none"
    note = (
        f"Hybrid search included [{refs}]"
        + (f" (scoped to {', '.join(mentioned_files)})" if mentioned_files else "")
        + ". Pages not listed were not included."
    )
    return blocks, note

def retrieve_context(user_prompt, vectorstore, all_pages, uploaded_files):
    subqueries = split_subqueries(user_prompt)
    if len(subqueries) == 1:
        blocks, note = _retrieve_single_blocks(
            subqueries[0], vectorstore, all_pages, uploaded_files, MAX_CONTEXT_CHARS
        )
        return "\n\n".join(b for _, b in blocks), note

    # Weighted budgets for multi-question prompts
    weights = [
        1.4 if is_exhaustive_query(sq) else (0.8 if is_comparison_query(sq) else 1.0)
        for sq in subqueries
    ]
    total_w = sum(weights)
    budgets = [max(2000, int(MAX_CONTEXT_CHARS * (w / total_w))) for w in weights]

    merged_blocks = []
    seen_full = set()
    seen_sig = set()
    notes = []

    for i, sq in enumerate(subqueries, 1):
        blocks, note = _retrieve_single_blocks(sq, vectorstore, all_pages, uploaded_files, budgets[i - 1])
        short_q = sq[:55] + ("..." if len(sq) > 55 else "")
        notes.append(f"Q{i} ({short_q}): {note}")
        for key, block_str in blocks:
            if len(key) == 3 and key[2] == "full":
                page_id = (key[0], key[1])
                if page_id in seen_full:
                    continue
                seen_full.add(page_id)
                merged_blocks.append(block_str)
            else:
                if (key[0], key[1]) in seen_full or key in seen_sig:
                    continue
                seen_sig.add(key)
                merged_blocks.append(block_str)

    # Enforce hard global cap across merged blocks
    final_blocks = []
    used = 0
    for b in merged_blocks:
        if used + len(b) > MAX_CONTEXT_CHARS and final_blocks:
            remaining = MAX_CONTEXT_CHARS - used
            if remaining >= 400:
                final_blocks.append(b[:remaining] + "\n...[truncated]")
            break
        final_blocks.append(b)
        used += len(b)

    return "\n\n".join(final_blocks), " | ".join(notes)

# --- STREAMING (WITH <br> & DOUBLE-BULLET SANITIZER) & VOICE FUNCTIONS ---
def groq_token_stream(stream_obj):
    buf = ""
    br_pattern = re.compile(r"[ \t]*<br\s*/?>[ \t]*", re.IGNORECASE)
    dup_bullet = re.compile(r"[ \t]*(?:•[ \t]*){2,}")
    lead_bullet_after = re.compile(r"[ \t]*•[ \t]*([-*])")

    for chunk in stream_obj:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if not delta:
            continue
        buf += delta
        buf = br_pattern.sub(" • ", buf)
        buf = dup_bullet.sub(" • ", buf)
        buf = lead_bullet_after.sub(r" \1", buf)

        hold = None
        lt_idx = buf.rfind("<")
        if lt_idx != -1 and len(buf) - lt_idx <= 6:
            candidate = buf[lt_idx:].lower()
            if any(tag.startswith(candidate) for tag in ("<br>", "<br/>", "<br />")):
                hold = lt_idx
        if hold is None and buf.rstrip(" \t").endswith("•"):
            hold = buf.rfind("•")
            while hold > 0 and buf[hold - 1] in (" ", "\t"):
                hold -= 1

        if hold is not None:
            if hold > 0:
                yield buf[:hold]
                buf = buf[hold:]
            continue

        yield buf
        buf = ""

    if buf:
        buf = br_pattern.sub(" • ", buf)
        buf = dup_bullet.sub(" • ", buf)
        buf = lead_bullet_after.sub(r" \1", buf)
        yield buf

def transcribe_voice(audio_file):
    audio_bytes = audio_file.getvalue()
    transcription = groq_client.audio.transcriptions.create(
        file=("voice_question.wav", audio_bytes),
        model="whisper-large-v3-turbo",
        temperature=0.0
    )
    return transcription.text.strip()

def main():
    # Keep CookieController mounted at top-level so JS cookie writes/deletes aren't aborted
    try:
        cookies = CookieController()
    except Exception:
        cookies = None

    if "vectorstore" not in st.session_state: st.session_state.vectorstore = None
    if "all_pages" not in st.session_state: st.session_state.all_pages = []
    if "messages" not in st.session_state: st.session_state.messages = []
    if "file_status" not in st.session_state: st.session_state.file_status = []
    if "uploaded_files" not in st.session_state: st.session_state.uploaded_files = []
    if "last_audio_hash" not in st.session_state: st.session_state.last_audio_hash = None
    if "workspace_loaded" not in st.session_state: st.session_state.workspace_loaded = False
    if "logged_out" not in st.session_state: st.session_state.logged_out = False
    if "user_email" not in st.session_state: st.session_state.user_email = None
    if "user_name" not in st.session_state: st.session_state.user_name = None
    if "user_picture" not in st.session_state: st.session_state.user_picture = None

    # Restore session from cookies automatically on refresh
    if st.session_state.user_email is None and not st.session_state.logged_out and cookies is not None:
        try:
            raw_cookie = cookies.get("cleverdocs_session")
            if raw_cookie:
                decoded_data = json.loads(urllib.parse.unquote(raw_cookie))
                st.session_state.user_email = decoded_data.get("email")
                st.session_state.user_name = decoded_data.get("name", "Authorized User")
                st.session_state.user_picture = decoded_data.get("picture", "https://www.w3schools.com/howto/img_avatar.png")
        except Exception:
            pass

    # --- 1. GOOGLE OAUTH GATEKEEPER ---
    login_gate = st.empty()
    if st.session_state.user_email is None:
        if not client_id or not client_secret:
            st.error("⚠️ System Offline: Missing Google OAuth Credentials in Environment Variables.")
            st.stop()

        AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
        TOKEN_URL = "https://oauth2.googleapis.com/token"
        REFRESH_TOKEN_URL = "https://oauth2.googleapis.com/token"

        oauth2 = OAuth2Component(client_id, client_secret, AUTHORIZE_URL, TOKEN_URL, REFRESH_TOKEN_URL, None)

        with login_gate.container():
            st.markdown('<div class="neon-text">⚡ CleverDocs</div>', unsafe_allow_html=True)

            _, col2, _ = st.columns([1, 2, 1])
            with col2:
                with st.container(border=True):
                    st.markdown("<h3 style='text-align: center;'>Secure Login Required</h3>", unsafe_allow_html=True)
                    st.markdown("<p style='color: #a1a1aa; text-align: center; margin-bottom: 20px;'>Sign in to access document analysis tools.</p>", unsafe_allow_html=True)

                    result = None
                    try:
                        result = oauth2.authorize_button(
                            name="Continue with Google",
                            icon="https://www.google.com/favicon.ico",
                            redirect_uri=redirect_uri,
                            scope="openid email profile",
                            key="google_login",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"⚠️ Auth Error: {str(e)}")
                        st.query_params.clear()

        if result and 'token' in result:
            id_token = result['token']['id_token']
            decoded = jwt.decode(id_token, options={"verify_signature": False})

            st.session_state.user_email = decoded.get('email', 'Authorized User')
            st.session_state.user_picture = decoded.get('picture', 'https://www.w3schools.com/howto/img_avatar.png')
            st.session_state.logged_out = False

            google_name = decoded.get('name', 'Authorized User')
            if st.session_state.user_email == "khanahad6510@gmail.com":
                st.session_state.user_name = "Abdul Ahad Khan (24BCD002)"
            else:
                st.session_state.user_name = google_name

            if cookies is not None:
                try:
                    session_data = {
                        "email": st.session_state.user_email,
                        "name": st.session_state.user_name,
                        "picture": st.session_state.user_picture
                    }
                    encoded_data = urllib.parse.quote(json.dumps(session_data))
                    cookies.set("cleverdocs_session", encoded_data, max_age=604800, path="/")
                except Exception:
                    pass

            st.query_params.clear()
            login_gate.empty()

    # --- 2. MAIN APPLICATION WORKSPACE ---
    if st.session_state.user_email is not None:
        if not st.session_state.workspace_loaded:
            load_user_workspace(st.session_state.user_email)
            st.session_state.workspace_loaded = True

        if "quota_left" not in st.session_state:
            st.session_state.quota_left = get_global_quota()

        just_logged_out = False

        with st.sidebar:
            profile_html = f"""
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 20px; padding: 10px; background: rgba(255,255,255,0.05); border-radius: 10px;">
                <img src="{st.session_state.user_picture}" width="45" height="45" style="border-radius: 50%; border: 2px solid #00f260; object-fit: cover;" referrerpolicy="no-referrer">
                <div style="line-height: 1.2; overflow: hidden;">
                    <div style="font-size: 0.75rem; color: #a1a1aa;">Welcome back,</div>
                    <div style="font-weight: 600; color: #ffffff; font-size: 0.95rem; white-space: nowrap; text-overflow: ellipsis; overflow: hidden;">{st.session_state.user_name}</div>
                </div>
            </div>
            """
            st.markdown(profile_html, unsafe_allow_html=True)

            if st.button("🚪 Secure Logout", use_container_width=True):
                if cookies is not None:
                    try:
                        cookies.remove("cleverdocs_session")
                    except Exception:
                        pass

                st.session_state.logged_out = True
                st.session_state.user_email = None
                st.session_state.user_name = None
                st.session_state.user_picture = None
                st.session_state.messages = []
                st.session_state.vectorstore = None
                st.session_state.all_pages = []
                st.session_state.file_status = []
                st.session_state.uploaded_files = []
                st.session_state.last_audio_hash = None
                st.session_state.workspace_loaded = False
                just_logged_out = True

            if not just_logged_out:
                st.markdown("---")
                st.markdown("<div style='font-size: 0.85rem; color: #a1a1aa; margin-bottom: 5px;'>⚡ Daily API Quota</div>", unsafe_allow_html=True)

                progress_val = max(0.0, min(1.0, st.session_state.quota_left / float(DAILY_LIMIT)))
                quota_bar = st.progress(progress_val)

                quota_color = "#ff4b4b" if st.session_state.quota_left < 5 else "#00f260"
                quota_text = st.empty()
                quota_text.markdown(
                    f"<div style='text-align: right; font-size: 0.8rem; color: {quota_color}; font-weight: bold;'>{st.session_state.quota_left} / {DAILY_LIMIT} Requests</div>",
                    unsafe_allow_html=True
                )

                st.markdown("---")
                st.markdown("<div style='font-size: 0.85rem; color: #a1a1aa; margin-bottom: 5px;'>🎙️ Voice Question (Whisper)</div>", unsafe_allow_html=True)
                voice_audio = st.audio_input(
                    "Ask out loud",
                    key="voice_input",
                    disabled=(st.session_state.quota_left <= 0),
                    label_visibility="collapsed"
                )
                if voice_audio is not None:
                    audio_bytes = voice_audio.getvalue()
                    audio_hash = hashlib.md5(audio_bytes).hexdigest()

                    if audio_hash != st.session_state.last_audio_hash:
                        st.session_state.last_audio_hash = audio_hash
                        with st.spinner("Transcribing voice..."):
                            try:
                                transcript = transcribe_voice(voice_audio)
                                if transcript:
                                    st.session_state.messages.append({"role": "user", "content": f"🎙️ {transcript}"})
                                    save_user_messages(st.session_state.user_email, st.session_state.messages)
                                else:
                                    st.warning("Could not hear anything. Try again.")
                            except Exception as e:
                                st.error(f"⚠️ Transcription failed: {e}")

                st.markdown("---")
                tab1, tab2 = st.tabs(["📄 Upload", "💾 History"])

                with tab1:
                    pdf_docs = st.file_uploader("Upload Files", accept_multiple_files=True, type=['pdf'])
                    if st.button("⚡ Initialize System"):
                        if pdf_docs:
                            with st.status("Processing Documents...", expanded=True) as status:
                                documents, all_pages, file_report = get_pdf_documents(pdf_docs)
                                st.session_state.file_status = file_report
                                st.session_state.uploaded_files = [
                                    f["name"] for f in file_report if f["status"] == "success"
                                ]

                                if documents:
                                    doc_chunks = get_document_chunks(documents)
                                    st.session_state.vectorstore = get_vectorstore(doc_chunks)
                                    st.session_state.all_pages = all_pages

                                    save_user_vectorstore(st.session_state.user_email, st.session_state.vectorstore)
                                    save_user_pages(st.session_state.user_email, st.session_state.all_pages)
                                    save_user_metadata(
                                        st.session_state.user_email,
                                        st.session_state.file_status,
                                        st.session_state.uploaded_files
                                    )

                                    status.update(label="✅ System Online", state="complete")
                                    st.rerun()
                                else:
                                    status.update(label="⚠️ Critical Failure", state="error")
                                    st.error("No readable text found.")
                                    st.stop()
                        else:
                            st.warning("No files detected.")

                    if st.session_state.file_status:
                        st.markdown("### 📊 File Status")
                        for f in st.session_state.file_status:
                            if f["status"] == "success":
                                st.markdown(f'<div class="status-box status-success">✅ {f["name"]}<br><small>{f["msg"]}</small></div>', unsafe_allow_html=True)
                            else:
                                st.markdown(f'<div class="status-box status-error">❌ {f["name"]}<br><small>{f["msg"]}</small></div>', unsafe_allow_html=True)

                        if st.button("🗑️ Clear Loaded Documents", use_container_width=True):
                            clear_user_documents(st.session_state.user_email)
                            st.session_state.vectorstore = None
                            st.session_state.all_pages = []
                            st.session_state.file_status = []
                            st.session_state.uploaded_files = []
                            st.rerun()

                with tab2:
                    st.header("Manage Chat")
                    if st.session_state.messages:
                        chat_text = "=== ⚡ CleverDocs History ⚡ ===\n\n"
                        for msg in st.session_state.messages:
                            role = "👤 USER" if msg["role"] == "user" else "🤖 AI"
                            chat_text += f"{role}:\n{msg['content']}\n\n" + ("-" * 30) + "\n\n"

                        st.download_button(
                            label="📄 Download Chat (.txt)",
                            data=chat_text,
                            file_name="cleverdocs_chat.txt",
                            mime="text/plain",
                            key=f"download_btn_{len(st.session_state.messages)}"
                        )
                    else:
                        st.info("No chat history to download.")

                    st.markdown("---")
                    if st.button("🛑 Clear Conversation"):
                        st.session_state.messages = []
                        save_user_messages(st.session_state.user_email, [])
                        st.rerun()

        if just_logged_out:
            st.markdown('<div class="neon-text">⚡ CleverDocs</div>', unsafe_allow_html=True)
            st.success("✅ You have been signed out securely.")
            if st.button("Back to Sign In"):
                st.rerun()
            return

        st.markdown('<div class="neon-text">⚡ CleverDocs</div>', unsafe_allow_html=True)

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if st.session_state.quota_left <= 0:
            st.chat_input("⚠️ Daily API Limit Reached. Check back tomorrow!", disabled=True)
        else:
            if prompt := st.chat_input("Ask about your documents..."):
                st.session_state.messages.append({"role": "user", "content": prompt})
                save_user_messages(st.session_state.user_email, st.session_state.messages)
                st.rerun()

        if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
            if st.session_state.vectorstore is None:
                with st.chat_message("assistant"):
                    st.error("⚠️ Please upload and process documents first.")
            else:
                with st.chat_message("assistant"):
                    raw_prompt = st.session_state.messages[-1]["content"]
                    user_prompt = raw_prompt.removeprefix("🎙️ ").strip()

                    with st.spinner("Analyzing documents..."):
                        context_text, coverage_note = retrieve_context(
                            user_prompt,
                            st.session_state.vectorstore,
                            st.session_state.all_pages,
                            st.session_state.uploaded_files
                        )

                        file_manifest = get_file_manifest(
                            st.session_state.uploaded_files,
                            st.session_state.all_pages
                        )

                        history_lines = []
                        for m in st.session_state.messages[-5:-1]:
                            snippet = m["content"].removeprefix("🎙️ ").strip()
                            if len(snippet) > 500:
                                snippet = snippet[:500] + "..."
                            history_lines.append(f"{m['role'].upper()}: {snippet}")
                        history_str = "\n".join(history_lines)

                        system_prompt = """You are CleverDocs, a universal, document-agnostic AI assistant capable of summarizing, analyzing, and answering questions about any type of PDF or multi-PDF collection.

RULES:
1. STRICT PAGE BOUNDARIES & CITATIONS:
   - Each excerpt is enclosed between `=== START DOCUMENT: <filename> | PAGE: <page> ===` and `=== END DOCUMENT: <filename> | PAGE: <page> ===`.
   - Always cite the exact filename and page number from those markers, e.g., `(filename.pdf, Page 2)`.
   - Never cite or extrapolate page numbers outside the markers or beyond each file's stated page count in `Uploaded Files`.
2. SUMMARIES & OVERVIEWS:
   - Adapt naturally to whatever the uploaded document(s) contain without assuming a fixed document category.
   - When summarizing multiple PDFs, cover every distinct document present in the context.
3. FACTUAL ACCURACY (NO HALLUCINATIONS):
   - Ground every factual claim strictly in the provided Document Context.
   - If a specific detail is absent but related info exists, state what is present and clearly note what is not explicitly stated.
   - If the topic is unrelated to the uploaded documents, reply: "I could not find the answer to this in the uploaded documents."
4. ANALYTICAL & EVALUATIVE QUESTIONS:
   - Base every comparison, analysis, critique, or conclusion strictly on details present in the Document Context without inventing facts.
5. TRANSPARENT COVERAGE & TOPIC ISOLATION:
   - Respect the `Retrieval Coverage` note. If pages were sampled, truncated, compacted, or omitted, state what was missing instead of claiming the summary or list is exhaustive.
   - Answer only the latest User Question (or all sub-questions if multiple are asked). Use Chat History only to resolve pronouns, and never copy unrelated lists from prior turns.
6. FORMATTING:
   - Use clean Markdown with bold key terms, concise bullet points, and short single-line values inside table cells (or headings + bullets for multi-point sections).
   - Never emit raw HTML tags like <br>."""

                        user_payload = f"""=== Uploaded Files (Total Pages) ===
{file_manifest}

=== Retrieval Coverage ===
{coverage_note}

=== Recent Chat History ===
{history_str}

=== Document Context ===
{context_text}

=== User Question ===
{user_prompt}"""

                    try:
                        stream = groq_client.chat.completions.create(
                            model=groq_model,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_payload}
                            ],
                            temperature=0.0,
                            stream=True
                        )
                        full_response = st.write_stream(groq_token_stream(stream))

                        if any(k in coverage_note.lower() for k in ("partial", "compact", "truncated", "hybrid")):
                            st.caption(f"Coverage note: {coverage_note}")

                        if st.session_state.quota_left > 0:
                            st.session_state.quota_left -= 1
                            update_global_quota(st.session_state.quota_left)
                            quota_bar.progress(max(0.0, min(1.0, st.session_state.quota_left / float(DAILY_LIMIT))))
                            new_color = "#ff4b4b" if st.session_state.quota_left < 5 else "#00f260"
                            quota_text.markdown(
                                f"<div style='text-align: right; font-size: 0.8rem; color: {new_color}; font-weight: bold;'>{st.session_state.quota_left} / {DAILY_LIMIT} Requests</div>",
                                unsafe_allow_html=True
                            )

                    except Exception as e:
                        full_response = f"⚠️ System Error: {str(e)}"
                        st.markdown(full_response)

                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                    save_user_messages(st.session_state.user_email, st.session_state.messages)

if __name__ == '__main__':
    main()