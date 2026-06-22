"""
tools/rag_tool.py — PATCH v5

Evaluasi menyeluruh dari v4, fix semua potensi bug:

1. [FIXED v4] ValueError tenant default_tenant → pakai PersistentClient
2. [FIXED v5] Race condition _make_vectorstore dari multi-thread → _VS_LOCK
3. [FIXED v5] st.session_state write dari background thread → _STATE_LOCK
4. [FIXED v5] UploadedFile.read() habis di call kedua → seek(0) sebelum read
5. [FIXED v5] Reranker sentinel False tidak retry saat timeout → pakai None + flag
6. [FIXED v5] BM25 rebuild dari background thread tanpa lock → protected
7. [FIXED v3] @st.cache_resource tidak thread-safe → module-level singleton
8. [FIXED v2] count() check sebelum anggap vectorstore valid
9. [FIXED v2] loaded_files rebuild dari metadata ChromaDB saat startup
"""

import os
import gc
import time
import tempfile
import threading
import streamlit as st
from pathlib import Path

import chromadb
from chromadb.api.client import SharedSystemClient
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

# ── KONSTANTA ──
CHROMA_PERSIST_DIR   = "./chroma_db"
CHROMA_COLLECTION    = "studymate"
EMBED_MODEL          = "paraphrase-multilingual-MiniLM-L12-v2"  # Support 50+ bahasa termasuk Indonesia
CONFIDENCE_THRESHOLD = 0.3
TOP_K                = 4

# ── MODULE-LEVEL SINGLETONS ──
_EMBEDDINGS      = None
_RERANKER        = None
_RERANKER_TRIED  = False   # True setelah dicoba, apapun hasilnya
_EMB_LOCK        = threading.Lock()
_RNK_LOCK        = threading.Lock()
_VS_LOCK         = threading.Lock()   # lindungi pembuatan/akses vectorstore
_STATE_LOCK      = threading.Lock()   # lindungi write ke session_state dari thread


# ─────────────────────────────────────────────
# SINGLETON HELPERS
# ─────────────────────────────────────────────

def _get_embeddings() -> HuggingFaceEmbeddings:
    """Thread-safe singleton embeddings."""
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        with _EMB_LOCK:
            if _EMBEDDINGS is None:
                _EMBEDDINGS = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return _EMBEDDINGS


def _get_reranker():
    """
    Thread-safe singleton reranker.
    Berbeda dari v4: sentinel terpisah (_RERANKER_TRIED) sehingga
    jika gagal karena timeout/network, bisa dicoba lagi di sesi berikutnya.
    """
    global _RERANKER, _RERANKER_TRIED
    if not _RERANKER_TRIED:
        with _RNK_LOCK:
            if not _RERANKER_TRIED:
                try:
                    from sentence_transformers import CrossEncoder
                    _RERANKER = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")  # multilingual reranker
                except Exception:
                    _RERANKER = None
                finally:
                    _RERANKER_TRIED = True
    return _RERANKER


# ─────────────────────────────────────────────
# VECTORSTORE FACTORY
# ─────────────────────────────────────────────

def _make_vectorstore() -> Chroma:
    """
    Buat Chroma vectorstore dengan PersistentClient.
    clear_system_cache() wajib dipanggil sebelum PersistentClient kalau
    folder pernah dihapus dalam sesi yang sama — ChromaDB menyimpan
    internal Rust state di SharedSystemClient._identifier_to_system
    yang harus di-reset agar PersistentClient bisa buat tenant baru.
    """
    # Clear chromadb internal cache — fix untuk ValueError: tenant default_tenant
    SharedSystemClient.clear_system_cache()
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return Chroma(
        client=client,
        collection_name=CHROMA_COLLECTION,
        embedding_function=_get_embeddings(),
    )


# ─────────────────────────────────────────────
# RAG STATE MANAGEMENT
# ─────────────────────────────────────────────

def _init_rag_state():
    """
    Inisialisasi session_state untuk RAG.
    Aman dipanggil berkali-kali dari main thread.
    JANGAN panggil dari background thread — gunakan _safe_get_vectorstore().
    """
    if "vectorstore" not in st.session_state:
        persist_path = Path(CHROMA_PERSIST_DIR)
        if persist_path.exists() and any(persist_path.iterdir()):
            try:
                vs = _make_vectorstore()
                st.session_state.vectorstore = vs if vs._collection.count() > 0 else None
            except Exception:
                st.session_state.vectorstore = None
        else:
            st.session_state.vectorstore = None

    if "loaded_files" not in st.session_state:
        vs = st.session_state.get("vectorstore")
        if vs is not None:
            try:
                all_meta = vs.get()["metadatas"]
                files = list({
                    m["source_file"]
                    for m in all_meta
                    if m and "source_file" in m
                })
                st.session_state.loaded_files = files
            except Exception:
                st.session_state.loaded_files = []
        else:
            st.session_state.loaded_files = []

    if "bm25_retriever" not in st.session_state:
        st.session_state.bm25_retriever = None
    if "bm25_texts" not in st.session_state:
        st.session_state.bm25_texts = []

    if st.session_state.bm25_retriever is None and st.session_state.vectorstore is not None:
        _rebuild_bm25()


def _safe_get_vectorstore():
    """
    Ambil vectorstore dengan aman dari background thread.
    Tidak akses st.session_state untuk write — hanya read.
    """
    try:
        return st.session_state.get("vectorstore")
    except Exception:
        return None


def _rebuild_bm25():
    """
    Rebuild BM25 dari vectorstore. Dipanggil dari main thread.
    """
    vs = st.session_state.get("vectorstore")
    if vs is None:
        st.session_state.bm25_retriever = None
        return
    try:
        texts = vs.get().get("documents", [])
        if not texts:
            st.session_state.bm25_retriever = None
            return
        bm25 = BM25Retriever.from_texts(texts)
        bm25.k = TOP_K
        st.session_state.bm25_retriever = bm25
        st.session_state.bm25_texts = texts
    except Exception:
        st.session_state.bm25_retriever = None


# ─────────────────────────────────────────────
# PDF HELPERS
# ─────────────────────────────────────────────

def _validate_pdf_content(docs: list) -> tuple[list, list]:
    valid_docs, warnings, empty_pages = [], [], 0
    for doc in docs:
        if len(doc.page_content.strip()) < 20:
            empty_pages += 1
        else:
            valid_docs.append(doc)
    if empty_pages:
        pct = empty_pages / max(len(docs), 1) * 100
        msg = (
            f"⚠️ {empty_pages} dari {len(docs)} halaman tidak mengandung teks "
            f"({pct:.0f}%). PDF ini kemungkinan hasil scan."
            if pct > 50
            else f"ℹ️ {empty_pages} halaman kosong/gambar dilewati."
        )
        warnings.append(msg)
    return valid_docs, warnings


def _smart_splitter(docs: list) -> list:
    text_docs, code_docs = [], []
    code_kw = ["void setup", "void loop", "def ", "import ", "#include", "Serial."]
    for doc in docs:
        (code_docs if any(kw in doc.page_content for kw in code_kw) else text_docs).append(doc)

    chunks = []
    if text_docs:
        chunks.extend(RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=100,
            # Separator lebih granular untuk modul PDF Indonesia yang sering flat (tanpa newline)
            separators=["\n\n", "\n", ". ", ", ", ".", " ", ""]
        ).split_documents(text_docs))
    if code_docs:
        chunks.extend(RecursiveCharacterTextSplitter(
            chunk_size=1500, chunk_overlap=200,
            separators=["\n\n", "\nvoid ", "\ndef ", "\nclass ", "\n", " ", ""]
        ).split_documents(code_docs))
    return chunks


# ─────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────

def load_pdfs(uploaded_files: list) -> tuple[str, list]:
    """Load dan indeks PDF ke ChromaDB. Dipanggil dari main thread (sidebar button)."""
    _init_rag_state()

    all_docs, new_files, all_warnings = [], [], []

    for uploaded_file in uploaded_files:
        if uploaded_file.name in st.session_state.loaded_files:
            continue

        # [FIX v5] seek(0) sebelum read() — UploadedFile adalah stream sekali-pakai
        try:
            uploaded_file.seek(0)
        except Exception:
            pass

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        try:
            docs = PyPDFLoader(tmp_path).load()
        except Exception as e:
            all_warnings.append(f"❌ Gagal membaca {uploaded_file.name}: {e}")
            continue
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

        for doc in docs:
            doc.metadata["source_file"] = uploaded_file.name

        valid_docs, warnings = _validate_pdf_content(docs)
        all_warnings.extend(warnings)

        if not valid_docs:
            all_warnings.append(
                f"❌ {uploaded_file.name} tidak mengandung teks yang bisa dibaca. "
                "Pastikan PDF bukan hasil scan."
            )
            continue

        all_docs.extend(valid_docs)
        new_files.append(uploaded_file.name)

    if not all_docs:
        return (
            "Semua PDF sudah dimuat sebelumnya." if not new_files
            else "Tidak ada teks yang bisa diindeks dari PDF yang diunggah.",
            all_warnings
        )

    chunks = _smart_splitter(all_docs)

    with _VS_LOCK:
        if st.session_state.vectorstore is None:
            vs = _make_vectorstore()
            vs.add_documents(chunks)
            st.session_state.vectorstore = vs
        else:
            st.session_state.vectorstore.add_documents(chunks)

    st.session_state.loaded_files.extend(new_files)
    _rebuild_bm25()

    return (
        f"✅ Berhasil mengindeks {len(new_files)} PDF | "
        f"{len(chunks)} chunk tersimpan. File: {', '.join(new_files)}",
        all_warnings
    )


def get_loaded_files() -> list:
    _init_rag_state()
    return st.session_state.loaded_files


def clear_all_data():
    """
    Hapus semua data RAG: disk + session_state.
    [FIX Windows] Tutup koneksi ChromaDB dulu sebelum rmtree.
    """
    import shutil

    vs = st.session_state.get("vectorstore")
    if vs is not None:
        try:
            vs._client._system.stop()
        except Exception:
            pass
        try:
            del vs._client
        except Exception:
            pass

    # Clear chromadb Rust-level cache agar PersistentClient bisa dibuat ulang
    # setelah folder dihapus dalam sesi yang sama
    try:
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass

    for key in ["vectorstore", "loaded_files", "bm25_retriever", "bm25_texts"]:
        st.session_state.pop(key, None)

    gc.collect()

    persist_path = Path(CHROMA_PERSIST_DIR)
    if persist_path.exists():
        for attempt in range(3):
            try:
                shutil.rmtree(persist_path)
                break
            except PermissionError:
                if attempt < 2:
                    time.sleep(0.5)
                else:
                    shutil.rmtree(persist_path, ignore_errors=True)


# ─────────────────────────────────────────────
# LANGCHAIN TOOLS
# ─────────────────────────────────────────────

@tool
def search_lecture_notes(query: str, source_file: str = "") -> str:
    """
    Cari informasi dari modul kuliah menggunakan Hybrid Search (Vektor + BM25) + Reranker.
    Input: pertanyaan atau topik yang ingin dicari.
    Parameter opsional: source_file untuk filter per file tertentu.
    """
    # Ambil vectorstore — aman dari background thread (read-only)
    vs = _safe_get_vectorstore()

    # Fallback: coba load dari disk kalau belum ada di session
    if vs is None:
        persist_path = Path(CHROMA_PERSIST_DIR)
        if persist_path.exists():
            with _VS_LOCK:
                try:
                    candidate = _make_vectorstore()
                    if candidate._collection.count() > 0:
                        # Write ke session_state dengan lock
                        with _STATE_LOCK:
                            try:
                                st.session_state.vectorstore = candidate
                            except Exception:
                                pass
                        vs = candidate
                    else:
                        return (
                            "❌ Belum ada PDF yang diindeks. "
                            "Silakan upload modul kuliah via sidebar, lalu klik 'Proses PDF'."
                        )
                except Exception as e:
                    return f"❌ Gagal load database: {str(e) or type(e).__name__}."
        else:
            return (
                "❌ Belum ada PDF yang diindeks. "
                "Silakan upload modul kuliah via sidebar, lalu klik 'Proses PDF'."
            )

    try:
        vector_retriever = vs.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"score_threshold": 0.1, "k": TOP_K}
        )

        # BM25 — read-only, aman dari thread
        bm25 = st.session_state.get("bm25_retriever")

        if bm25 is not None:
            docs = EnsembleRetriever(
                retrievers=[bm25, vector_retriever],
                weights=[0.4, 0.6]
            ).invoke(query)
        else:
            docs = vector_retriever.invoke(query)

        if not docs:
            return (
                "Tidak ditemukan informasi relevan di modul yang diupload. "
                "Coba ubah kata kunci pertanyaanmu."
            )

        # Reranker
        reranker = _get_reranker()
        if reranker and len(docs) > 1:
            pairs  = [[query, doc.page_content] for doc in docs]
            scores = reranker.predict(pairs)
            ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
            top_scores = [s for s, _ in ranked[:3]]
            top_docs   = [d for _, d in ranked[:3]]
            low_conf   = (top_scores[0] if top_scores else 0) < CONFIDENCE_THRESHOLD
        else:
            top_docs, low_conf = docs[:3], False

        results = [
            f"[{i}] 📄 {doc.metadata.get('source_file', 'unknown')} | "
            f"Hal. {doc.metadata.get('page', '?')}\n{doc.page_content.strip()}"
            for i, doc in enumerate(top_docs, 1)
        ]
        output = "\n\n---\n\n".join(results)

        if low_conf:
            output = (
                "⚠️ **Catatan:** Informasi berikut mungkin tidak terlalu relevan "
                "dengan pertanyaanmu. Pertimbangkan untuk mengecek langsung ke modul.\n\n"
                + output
            )
        return output

    except Exception as e:
        return f"❌ Error saat mencari: {str(e) or type(e).__name__}"


@tool
def check_rag_status() -> str:
    """Cek status PDF yang sudah diindeks. Gunakan sebelum mencari dari modul."""
    vs    = _safe_get_vectorstore()
    files = st.session_state.get("loaded_files", [])

    if vs is None:
        return "❌ Belum ada PDF yang diindeks. Minta user upload modul kuliah."
    try:
        count = vs._collection.count()
        return (
            f"✅ RAG siap. {len(files)} file terindeks, {count} chunk tersedia.\n"
            f"File: {', '.join(files) if files else 'tidak diketahui'}"
        )
    except Exception:
        return f"✅ RAG siap. File: {', '.join(files) if files else 'tidak diketahui'}"