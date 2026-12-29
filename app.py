"""StudyMate AI: tampilan Streamlit. Semua data pengunjung hidup di st.session_state."""

import logging
import os
from html import escape
from pathlib import Path

import streamlit as st

import quota
from agent import MODEL, ask, build_agent, make_llm
from tools.rag_tool import MAX_FILE_MB, MAX_FILES, RagStore, get_embedder, get_reranker

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("studymate.app")


def server_key() -> str:
    """Key demo: dari environment (Docker) atau Secrets (Streamlit Cloud)."""
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY", "")
        except FileNotFoundError:
            pass  # tidak ada secrets.toml; pengunjung memakai key sendiri
    return key.strip()


SERVER_KEY = server_key()
SAMPLE = Path(__file__).parent / "contoh" / "modul-sensor-dan-pid.pdf"
MAX_CHARS = 8000

st.set_page_config(page_title="StudyMate AI", page_icon="📚", layout="wide")

st.markdown("""
<style>
        code, pre { white-space: pre-wrap !important; word-wrap: break-word !important; line-height: 1.5 !important; }
    #MainMenu, footer { visibility: hidden; }
    .block-container { padding-top: 72px !important; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%); border-right: 1px solid #2d2d4e; }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    .logo-area { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 16px; padding: 20px; margin-bottom: 20px; text-align: center; }
    .logo-title { font-size: 22px; font-weight: 700; color: white !important; margin: 8px 0 4px; }
    .logo-sub { font-size: 12px; color: rgba(255,255,255,0.75) !important; margin: 0; }
    .api-hint { background: rgba(102,126,234,0.1); border: 1px solid rgba(102,126,234,0.3); border-radius: 10px; padding: 10px 12px; font-size: 11px; color: #a5b4fc !important; margin-bottom: 12px; line-height: 1.5; }
    .api-hint a { color: #818cf8 !important; }
    .file-card { background: rgba(102,126,234,0.15); border: 1px solid rgba(102,126,234,0.3); border-radius: 10px; padding: 8px 12px; margin-bottom: 6px; font-size: 12px; color: #a5b4fc !important; }
    .feature-card { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1); border-radius: 10px; padding: 10px 14px; margin-bottom: 8px; font-size: 12px; color: #cbd5e1 !important; line-height: 1.5; }
    .feature-card b { color: #a5b4fc !important; }
    .main-header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 20px; padding: 32px 40px; margin-bottom: 24px; }
    .main-header h1 { font-size: 32px; font-weight: 700; margin: 0 0 8px; color: white !important; }
    .main-header p { font-size: 15px; margin: 0; opacity: 0.85; color: white !important; }
    .stats-bar { display: flex; gap: 12px; margin-bottom: 24px; flex-wrap: wrap; }
    .stat-chip { background: #1e1e2e; border: 1px solid #2d2d4e; border-radius: 30px; padding: 6px 16px; font-size: 12px; color: #a5b4fc; display: inline-flex; align-items: center; gap: 6px; }
    .stat-chip.active { background: rgba(102,126,234,0.2); border-color: #667eea; }
    .stButton button { background: #1e1e2e !important; border: 1px solid #2d2d4e !important; border-radius: 12px !important; color: #e2e8f0 !important; font-size: 13px !important; padding: 12px 16px !important; text-align: left !important; width: 100% !important; height: auto !important; white-space: normal !important; }
    .stButton button:hover { background: rgba(102,126,234,0.2) !important; border-color: #667eea !important; color: #a5b4fc !important; }
    [data-testid="stChatMessage"] { background: #1e1e2e !important; border: 1px solid #2d2d4e !important; border-radius: 16px !important; margin-bottom: 12px !important; padding: 14px 20px !important; }
    [data-testid="stChatInput"] textarea { background: transparent !important; border: none !important; border-radius: 14px !important; color: #e2e8f0 !important; }
    [data-testid="stChatInput"] textarea:focus { border-color: #667eea !important; box-shadow: 0 0 0 3px rgba(102,126,234,0.2) !important; }
    .section-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #64748b !important; margin: 16px 0 8px; }
    .example-label { font-size: 13px; color: #64748b; margin-bottom: 12px; font-weight: 500; }
    .stApp { background: #0f0f1a; }
    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #2d2d4e; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Menyiapkan model pencarian...")
def warm_up():
    """Muat model bersama sekali saja. Model tidak menyimpan data pengguna."""
    get_embedder()
    get_reranker()
    return True


state = st.session_state
if "store" not in state:
    state.store = RagStore()
    state.messages = []
    state.asked = 0
    state.agent = None
    state.agent_key = None


def use_key(key: str) -> None:
    """Agent dibuat per sesi. Key tidak pernah ditulis ke environment atau log."""
    if key != state.agent_key:
        state.agent = build_agent(make_llm(key), state.store) if key else None
        state.agent_key = key


def add_file(name: str, data: bytes) -> None:
    warm_up()
    with st.spinner("Membaca dan mengindeks PDF..."):
        ok, msg = state.store.add_pdf(name, data)
    (st.success if ok else st.warning)(msg)


# ── SIDEBAR ──
with st.sidebar:
    st.markdown("""
    <div class="logo-area">
        <div style="font-size:36px">📚</div>
        <p class="logo-title">StudyMate AI</p>
        <p class="logo-sub">Asisten belajar Mekatronika & AI</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p class="section-label">Modul</p>', unsafe_allow_html=True)
    if SAMPLE.exists() and st.button("Pakai contoh modul / Use sample PDF", width="stretch"):
        add_file(SAMPLE.name, SAMPLE.read_bytes())

    uploaded = st.file_uploader(
        f"Atau unggah PDF sendiri (maks. {MAX_FILES} file, {MAX_FILE_MB} MB)",
        type=["pdf"], accept_multiple_files=True,
    )
    if uploaded and st.button("Proses PDF", type="primary", width="stretch"):
        for f in uploaded:
            add_file(f.name, f.getvalue())
    st.caption(
        "PDF hanya disimpan di memori selama sesi ini dan potongannya dikirim ke Gemini "
        "untuk menjawab. Jangan unggah dokumen rahasia."
    )

    for name in state.store.files:
        st.markdown(f'<div class="file-card">📄 {escape(name[:40])}</div>', unsafe_allow_html=True)

    with st.expander("Pakai API key sendiri", expanded=not SERVER_KEY):
        own_key = st.text_input(
            "Gemini API key", type="password",
            help="Hanya dipakai di sesi ini, tidak disimpan. Gratis di aistudio.google.com/apikey",
        ).strip()

    col1, col2 = st.columns(2)
    if col1.button("Hapus chat", width="stretch"):
        state.messages = []
        st.rerun()
    if col2.button("Hapus semua", width="stretch"):
        state.store.clear()
        state.messages = []
        st.rerun()

# ── MAIN AREA ──
st.markdown("""
<div class="main-header">
    <h1>📚 StudyMate AI</h1>
    <p>Tanya dari modul kuliah · Ringkas jurnal ilmiah · Debug kode Arduino & Python</p>
    <p>Ask in English or Indonesian. Load the sample PDF in the sidebar to start.</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Menyiapkan agent... / Starting up..."):
    use_key(own_key or SERVER_KEY)
own = bool(own_key)
left = quota.PER_SESSION - state.asked

chips = [f"📄 {len(state.store.files)} PDF", f"🤖 {MODEL}"]
if state.agent and not own:
    chips.append(f"💬 Sisa {max(left, 0)} pertanyaan")
st.markdown(
    '<div class="stats-bar">' + "".join(f'<span class="stat-chip">{c}</span>' for c in chips) + "</div>",
    unsafe_allow_html=True,
)

if not state.agent:
    st.info("Masukkan Gemini API key di sidebar untuk mulai.")

for msg in state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = None
if state.agent and not state.messages:
    st.markdown('<p class="example-label">Contoh pertanyaan:</p>', unsafe_allow_html=True)
    examples = [
        "Dari modul, apa beda akselerometer dan giroskop?",
        "What does the module say about integral windup?",
        "Ringkas paper: Attention Is All You Need",
        "Debug kode ini:\nvoid setup() {\n  Serial.println(\"test\")\n}\nvoid loop() {}",
    ]
    cols = st.columns(2)
    for i, text in enumerate(examples):
        if cols[i % 2].button(text, key=f"ex_{i}"):
            prompt = text

typed = st.chat_input("Tanya dari modul, judul jurnal, atau kode yang error...",
                      disabled=not state.agent, max_chars=MAX_CHARS)
prompt = typed or prompt

if prompt and state.agent:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        if not own and left <= 0:
            st.warning("Jatah pertanyaan demo di sesi ini habis. Kamu bisa lanjut dengan API key sendiri.")
        elif not own and not quota.DAILY.take():
            st.warning("Kuota demo hari ini habis. Coba lagi besok atau pakai API key sendiri.")
        else:
            state.asked += 0 if own else 1
            state.messages.append({"role": "user", "content": prompt})
            with st.spinner("Sedang berpikir..."):
                try:
                    if state.store.files:
                        warm_up()
                    answer = ask(state.agent, state.messages)
                except Exception as e:
                    # Rincian error hanya ke log server; bisa memuat data internal.
                    log.error("Agent gagal: %s", type(e).__name__)
                    answer = "Maaf, jawaban gagal dibuat. Coba lagi sebentar, atau periksa API key kalau memakai key sendiri."
            state.messages.append({"role": "assistant", "content": answer})
            st.rerun()
