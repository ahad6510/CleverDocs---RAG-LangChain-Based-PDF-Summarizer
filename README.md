# ⚡ CleverDocs: Intelligent RAG & AI-Powered Document Analysis

**CleverDocs** is a production-ready, dark-mode **RAG (Retrieval-Augmented Generation)** application that transforms how you interact with your PDFs. Built for extreme speed and resilience, CleverDocs combines real-time token streaming, voice-to-text querying, multi-document source citations, secure authentication, and a hybrid local OCR pipeline to read even scanned documents without relying on rate-limited cloud vision APIs. 🧠💨

**🚀 [Launch CleverDocs Live](https://cleverdocs---rag-langchain-based-pdf-summarizer-cdetlxutxrsnzq.streamlit.app/)**

---

## ✨ Key Capabilities

- **⚡ Real-Time Token Streaming:** Powered by the **Groq API** (`openai/gpt-oss-120b`), streaming answers word-by-word via `st.write_stream()` for near-instant responsiveness.
- **🎙️ Voice Questions (Whisper):** Ask questions out loud directly from the sidebar using Streamlit's native `st.audio_input()` and sub-second transcription via Groq's **`whisper-large-v3-turbo`**.
- **📚 Multi-PDF Awareness & Citations:** Upload multiple PDFs at once—every retrieved chunk tracks its exact filename and page number so responses include verifiable `(filename, Page X)` citations.
- **👁️ Hybrid Local OCR:** A resilient fallback system utilizing `pdfplumber` for digital text and `RapidOCR` (ONNX) with `PyMuPDF` (`pymupdf`) for fast, local extraction of scanned or image-only PDFs.
- **🔍 Precision Vector Search:** Built on **FAISS**, **HuggingFace (`all-MiniLM-L6-v2`)** embeddings, and `RecursiveCharacterTextSplitter` with `k=8` context retrieval.
- **🔐 Secure Auth:** Frictionless Google OAuth2 login with persistent browser cookies—no more "re-login" fatigue.
- **📊 Live Quota Engine:** Tracks shared daily API usage (80 requests/day) with real-time in-place progress bar updates and automatic midnight resets.

---

## 🏗️ The Engineering Blueprint

| Category | Technology |
| --- | --- |
| **Orchestration & UI** | `LangChain`, `Streamlit` (`st.write_stream`, `st.audio_input`) |
| **LLM & Speech-to-Text** | `Groq API` (`openai/gpt-oss-120b`, `whisper-large-v3-turbo`) |
| **Vision & Extraction** | `pdfplumber`, `RapidOCR (ONNX)`, `PyMuPDF` |
| **Search & Retrieval** | `FAISS`, `all-MiniLM-L6-v2`, `RecursiveCharacterTextSplitter` |
| **Security & Persistence** | `OAuth2`, `JWT`, `CookieController` |

---

## 🎓 Why CleverDocs?

Most RAG apps break the moment they hit a scanned PDF, a multi-document upload, or a cloud rate limit. CleverDocs is built for **resilience**:

1. **Independent Extraction:** Bypasses congested cloud vision servers by running lightweight ONNX OCR directly in your environment.
2. **Grounded & Analytical:** Strict anti-hallucination rules prevent fabricated facts while still supporting objective analysis, reviews, and multi-document synthesis.
3. **Zero-Friction UX:** Combines persistent OAuth sessions, live streaming output, voice input, and downloadable `.txt` chat transcripts in one clean workspace.

---

## 👨‍💻 Developed By

**Abdul Ahad Khan** ([@ahad6510](https://github.com/ahad6510)) with ❤️.git 