import streamlit as st
import os
import jwt
import json
import shutil
import hashlib
import urllib.parse
from datetime import date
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

# --- GLOBAL SHARED DATABASE FUNCTIONS ---
DB_FILE = "global_quota.json"
DAILY_LIMIT = 80
SESSIONS_DIR = "user_sessions"

def get_global_quota():
    today = str(date.today())
    if not os.path.exists(DB_FILE):
        return DAILY_LIMIT
    with open(DB_FILE, "r") as f:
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
    with open(DB_FILE, "w") as f:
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

def save_user_vectorstore(email, vectorstore):
    faiss_path = os.path.join(get_user_dir(email), "faiss_index")
    vectorstore.save_local(faiss_path)

def load_user_workspace(email):
    user_dir = get_user_dir(email)
    messages_path = os.path.join(user_dir, "messages.json")
    meta_path = os.path.join(user_dir, "metadata.json")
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
    faiss_path = os.path.join(user_dir, "faiss_index")
    meta_path = os.path.join(user_dir, "metadata.json")
    if os.path.exists(faiss_path):
        shutil.rmtree(faiss_path, ignore_errors=True)
    if os.path.exists(meta_path):
        os.remove(meta_path)

# --- CONFIGURATION ---
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
client_id = os.getenv("GOOGLE_CLIENT_ID")
client_secret = os.getenv("GOOGLE_CLIENT_SECRET")
redirect_uri = os.getenv("REDIRECT_URI", "http://localhost:8501/component/streamlit_oauth.authorize_button")
groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

if not groq_api_key and "GROQ_API_KEY" in st.secrets:
    groq_api_key = st.secrets["GROQ_API_KEY"]
    client_id = st.secrets.get("GOOGLE_CLIENT_ID", client_id)
    client_secret = st.secrets.get("GOOGLE_CLIENT_SECRET", client_secret)
    redirect_uri = st.secrets.get("REDIRECT_URI", redirect_uri)
    groq_model = st.secrets.get("GROQ_MODEL", groq_model)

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

# --- LOGIC FUNCTIONS ---
def get_pdf_documents(pdf_docs):
    documents = []
    file_status = []

    for pdf in pdf_docs:
        try:
            pdf.seek(0)
            pdf_bytes = pdf.read()
            pdf.seek(0)
            file_pages = []

            # 1. Native Digital Text Extraction (page-by-page)
            with pdfplumber.open(pdf) as pdf_reader:
                for page_idx, page in enumerate(pdf_reader.pages):
                    content = page.extract_text() or ""
                    if content.strip():
                        file_pages.append(
                            Document(
                                page_content=content,
                                metadata={"source": pdf.name, "page": page_idx + 1}
                            )
                        )

            # 2. Local RapidOCR Fallback (for scanned/image-only PDFs)
            if not file_pages:
                try:
                    pdf_document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                    for page_num in range(len(pdf_document)):
                        page = pdf_document.load_page(page_num)
                        pix = page.get_pixmap()
                        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)

                        ocr_results, _ = ocr_reader(img_array)
                        if ocr_results:
                            page_text = " ".join([result[1] for result in ocr_results])
                            if page_text.strip():
                                file_pages.append(
                                    Document(
                                        page_content=page_text,
                                        metadata={"source": pdf.name, "page": page_num + 1}
                                    )
                                )
                except Exception as ocr_e:
                    print(f"RapidOCR Fallback Failed for {pdf.name}: {ocr_e}")

            if not file_pages:
                file_status.append({"name": pdf.name, "status": "failed", "msg": "Completely Unreadable"})
            else:
                documents.extend(file_pages)
                file_status.append({"name": pdf.name, "status": "success", "msg": f"Read Successfully ({len(file_pages)} pages)"})

        except Exception as e:
            print(f"Error processing {pdf.name}: {e}")
            file_status.append({"name": pdf.name, "status": "failed", "msg": "Error Processing File"})

    return documents, file_status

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
    vectorstore = FAISS.from_documents(documents=doc_chunks, embedding=embeddings)
    return vectorstore

def groq_token_stream(stream_obj):
    for chunk in stream_obj:
        content = chunk.choices[0].delta.content
        if content:
            yield content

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
            # Wipe login screen cleanly without calling st.rerun() so cookie JS completes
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
                                documents, file_report = get_pdf_documents(pdf_docs)
                                st.session_state.file_status = file_report
                                st.session_state.uploaded_files = [
                                    f["name"] for f in file_report if f["status"] == "success"
                                ]

                                if documents:
                                    doc_chunks = get_document_chunks(documents)
                                    st.session_state.vectorstore = get_vectorstore(doc_chunks)

                                    save_user_vectorstore(st.session_state.user_email, st.session_state.vectorstore)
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

                    with st.spinner("Searching documents..."):
                        docs = st.session_state.vectorstore.similarity_search(user_prompt, k=8)
                        context_blocks = []
                        for doc in docs:
                            src = doc.metadata.get("source", "Unknown")
                            pg = doc.metadata.get("page", "?")
                            context_blocks.append(f"\n{doc.page_content}")
                        context_text = "\n\n---\n\n".join(context_blocks)

                        uploaded_list = ", ".join(st.session_state.uploaded_files) if st.session_state.uploaded_files else "Unknown"

                        history_str = ""
                        for m in st.session_state.messages[-5:-1]:
                            history_str += f"{m['role'].upper()}: {m['content']}\n"

                        system_prompt = """You are an elite document analysis AI embedded in the CleverDocs system.
Your objective is to answer the user's question based strictly on the provided Document Context.

CRITICAL RULES:
1. MULTI-DOCUMENT AWARENESS & CITATIONS: The user may upload multiple separate PDFs. Always treat each filename in the `` tags as a distinct document, and cite the filename and page number (e.g., `(ticket01.pdf, Page 1)`) when referencing facts.
2. DOCUMENT OVERVIEW: When asked what the uploaded document(s) are about or to summarize them, synthesize all distinct documents present in the context rather than focusing on a single section or merging separate files into one.
3. FACTUAL QUESTIONS (NO HALLUCINATIONS): For factual questions, ONLY use information explicitly present in the Document Context.
   - If the exact detail is missing but related info exists (e.g., an education entry says "Aug 2024 – Present" without an explicit graduation year), state what IS in the document and clearly note that the exact detail is not explicitly mentioned.
   - If the topic is completely unrelated to the uploaded documents, state: "I could not find the answer to this in the uploaded documents."
4. ANALYTICAL & EVALUATIVE QUESTIONS: If the user asks you to rate, critique, review, compare, or give feedback (e.g., "rate this resume out of 10 for SDE roles"), provide an objective evaluation and score strictly grounded in the details present in the Document Context. Never invent facts or credentials.
5. FORMATTING: Use clean Markdown with bold key terms, concise bullet points, and tables where helpful. Never use raw HTML tags like <br> inside Markdown tables."""

                        user_payload = f"""=== Uploaded Files ===
{uploaded_list}

=== Chat History ===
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
                            temperature=0.2,
                            stream=True
                        )
                        full_response = st.write_stream(groq_token_stream(stream))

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